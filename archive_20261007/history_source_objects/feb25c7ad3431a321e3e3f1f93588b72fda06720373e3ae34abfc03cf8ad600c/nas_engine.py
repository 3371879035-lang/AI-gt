"""FIT-internal first-order architecture search and fresh hard-graph training.

Only ordinary W sees A risk; learned alpha sees B risk after 50 W warmup steps.
Uniform arm computes the same B gradient and discards it. No query data is needed.
"""
from __future__ import annotations
import copy
import hashlib
import json
import random
import numpy as np
import torch
from nas_model import create_supernet, create_hard_model
from state_tools import cpu_tree, digest, rng_state, restore_rng, runtime_identity, require

SCHEMA = 'bilevel_edge_complete_state_v1'
HARD_SCHEMA = 'fresh_hard_edge_complete_state_v1'


def id_hash(ids):
    return hashlib.sha256(json.dumps(list(ids), ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def stratified_split(fit, seed=742):
    """Feature-only split; odd stratum extra assigned deterministically to reach half."""
    x = torch.as_tensor(fit['raw22']).detach().cpu().numpy()
    ids = list(map(str, fit['ids']))
    require(x.ndim == 2 and x.shape[1] == 22 and len(x) == len(ids), 'Ordered raw22 FIT')
    require(len(ids) == len(set(ids)) and len(ids) >= 4 and len(ids) % 2 == 0, 'Unique even FIT population')
    cat = x[:, 21]
    require(np.isin(cat, [0., 1.]).all(), 'Official binary category')
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(cat == c) for c in (0., 1.)]
    for rows in groups:
        rng.shuffle(rows)
    allocations = [len(rows) // 2 for rows in groups]
    remaining = len(ids) // 2 - sum(allocations)
    for j in range(len(groups)):
        if remaining and len(groups[j]) % 2:
            allocations[j] += 1; remaining -= 1
    require(remaining == 0, 'Balanced feature-only split')
    a = sorted(int(i) for rows, count in zip(groups, allocations) for i in rows[:count])
    b = sorted(int(i) for rows, count in zip(groups, allocations) for i in rows[count:])
    require(len(a) == len(b) == len(ids) // 2 and not set(a) & set(b) and sorted(a+b) == list(range(len(ids))), 'Disjoint exhaustive A/B')
    ai = [ids[i] for i in a]; bi = [ids[i] for i in b]
    return {'seed': seed, 'stratification': 'official category only, no labels',
            'A_indices': a, 'B_indices': b, 'A_ids': ai, 'B_ids': bi,
            'A_ids_sha256': id_hash(ai), 'B_ids_sha256': id_hash(bi),
            'original_ordered_FIT_ids_sha256': id_hash(ids)}


def subset(fit, rows):
    index = torch.tensor(rows, dtype=torch.long)
    x = torch.as_tensor(fit['raw22']).detach().cpu()[index].clone()
    y = torch.as_tensor(fit['targets']).detach().cpu()[index].clone()
    return {'raw22': x, 'targets': y, 'ids': [str(fit['ids'][i]) for i in rows],
            'feature_names': list(fit['feature_names']), 'fit_units': y.abs().mean(0),
            'scope': str(fit.get('scope', 'synthetic'))}


def seed_all(seed, device):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)


def physical_metric(y, p):
    y = y.detach().double().cpu(); p = p.detach().double().cpu()
    require(p.shape == y.shape and bool(torch.isfinite(p).all()), 'Finite physical metrics')
    error = (p-y).abs(); w = error.sum(0) / y.abs().sum(0)
    return {'wmape_iron': float(w[0]), 'wmape_time': float(w[1]),
            'mae_iron': float(error[:, 0].mean()), 'mae_time': float(error[:, 1].mean()),
            'local_score': float(100. - 50. * w.sum())}


def norm(values):
    return float(sum(float(v.detach().double().square().sum()) for v in values)**.5)


def checked_snapshot(s, schema):
    require(s.get('schema') == schema, 'Checkpoint schema')
    require(digest({k: v for k, v in s.items() if k != 'complete_state_sha256'}) == s.get('complete_state_sha256'), 'Complete state digest')
    return s['computational_state']


def validate_adam(optimizer, parameters, steps, lr, betas):
    require(len(optimizer.param_groups) == 1, 'Single optimizer role group')
    group = optimizer.param_groups[0]
    require(len(group['params']) == len(parameters) and all(a is b for a, b in zip(group['params'], parameters)), 'Exact role parameter objects')
    require(group['lr'] == lr and tuple(group['betas']) == betas and group['weight_decay'] == 0., 'Frozen Adam role recipe')
    require(group['foreach'] is False and group['fused'] is False, 'Deterministic plain Adam')
    for p in parameters:
        state = optimizer.state.get(p, {})
        if steps == 0:
            require(not state, 'No optimizer history before updates'); continue
        require(set(state) == {'step', 'exp_avg', 'exp_avg_sq'} and float(state['step']) == steps, 'Actual Adam age')
        for key in ('exp_avg', 'exp_avg_sq'):
            v = state[key]
            require(v.shape == p.shape and v.device == p.device and bool(torch.isfinite(v).all()), 'Finite role moments')


class _Common:
    def predict(self, raw22, batch_size=128):
        require(type(batch_size) is int and batch_size > 0, 'Positive decode batch size')
        before = digest(self.computational_state())
        x = torch.as_tensor(raw22, dtype=torch.float32, device=self.device)
        require(x.ndim == 2 and x.shape[1] == 22 and bool(torch.isfinite(x).all()), 'Features-only raw22')
        mode = self.model.training
        try:
            self.model.eval()
            with torch.inference_mode():
                p = torch.cat([self.model(x[i:i+batch_size]).cpu() for i in range(0, len(x), batch_size)]) if len(x) else torch.empty((0, 2))
        finally:
            self.model.train(mode)
        require(p.shape == (len(x), 2) and bool(torch.isfinite(p).all()), 'Finite physical decoder')
        require(digest(self.computational_state()) == before, 'Decode leaves complete state unchanged')
        return p

    def buffers(self):
        return {n: v for n, v in self.model.named_buffers()}

    def _validate_model(self):
        require(digest(self.buffers()) == self.statistics_digest, 'All normalization/statistics/graph buffers immutable')
        require(all(bool(torch.isfinite(p).all()) for p in self.model.parameters()), 'Finite model parameters')


class Engine(_Common):
    def __init__(self, fit, config, binding, device='cuda', max_updates=500):
        require(isinstance(config, dict) and isinstance(binding, dict) and bool(binding), 'Explicit frozen config/binding')
        require(type(max_updates) is int and max_updates >= 0, 'Independent finite cap')
        self.config = copy.deepcopy(config); self.binding = copy.deepcopy(binding)
        self.arm = config.get('arm', 'L'); self.seed = int(config.get('seed', 742))
        require(self.arm in ('L', 'U') and self.seed == 742, 'Frozen two arms and seed742')
        self.batch_A = int(config.get('batch_A', 128)); self.batch_B = int(config.get('batch_B', 128))
        self.lr_W = float(config.get('lr_W', config.get('weight_lr', .001)))
        self.lr_alpha = float(config.get('lr_alpha', config.get('alpha_lr', .0003)))
        self.warmup = int(config.get('warmup_W_only', 50))
        require(self.batch_A == self.batch_B == 128 and self.lr_W == .001 and self.lr_alpha == .0003 and self.warmup == 50, 'Frozen first-order recipe')
        require(float(config.get('clip_W', 5.)) == 5. and config.get('clip_alpha') is None, 'W clip5, no alpha clipping')
        self.device = torch.device(device); self.max_updates = max_updates
        require(self.device.type in ('cpu', 'cuda'), 'CPU or CUDA')
        seed_all(self.seed, self.device)
        self.split = stratified_split(fit, self.seed)
        self.A = subset(fit, self.split['A_indices']); self.B = subset(fit, self.split['B_indices'])
        self.model = create_supernet(self.A, config).to(device=self.device, dtype=torch.float32)
        self.W = list(self.model.weight_parameters()); self.alpha = list(self.model.arch_parameters())
        require(self.W and self.alpha and not set(map(id, self.W)) & set(map(id, self.alpha)), 'Disjoint W/alpha roles')
        require(set(map(id, self.W+self.alpha)) == set(map(id, self.model.parameters())), 'Every parameter has exactly one role')
        self.optimizerW = torch.optim.Adam(self.W, lr=self.lr_W, betas=(.9, .999), weight_decay=0., foreach=False, fused=False)
        self.optimizerA = torch.optim.Adam(self.alpha, lr=self.lr_alpha, betas=(.5, .999), weight_decay=0., foreach=False, fused=False)
        self.xA = self.A['raw22'].to(self.device, torch.float32); self.yA = self.A['targets'].to(self.device, torch.float32)
        self.xB = self.B['raw22'].to(self.device, torch.float32); self.yB = self.B['targets'].to(self.device, torch.float32)
        require(self.yA.shape == (len(self.xA), 2) and self.yB.shape == (len(self.xB), 2), 'A/B target dimensions')
        require(all(bool(torch.isfinite(v).all()) for v in (self.xA, self.xB, self.yA, self.yB)), 'Finite A/B packets')
        require(bool((self.yA > 0).all() and (self.yB > 0).all()), 'Positive legal FIT physical targets')
        self.sampler_A = torch.Generator(device='cpu').manual_seed(self.seed)
        self.sampler_B = torch.Generator(device='cpu').manual_seed(self.seed+1)
        self.step = 0; self.alpha_updates = 0; self.B_gradient_evaluations = 0; self.counts = self._counts()
        self.runtime = runtime_identity(self.device)
        self.statistics_digest = digest(self.buffers())
        self.initial_weights_digest = digest(self.W); self.initial_alpha_digest = digest(self.alpha)
        self.immutable = {'config': copy.deepcopy(config), 'binding': copy.deepcopy(binding), 'arm': self.arm,
            'split': copy.deepcopy(self.split), 'A_features': digest(self.xA), 'A_targets': digest(self.yA),
            'B_features': digest(self.xB), 'B_targets': digest(self.yB), 'feature_names': list(fit['feature_names']),
            'initial_weights_digest': self.initial_weights_digest, 'initial_alpha_digest': self.initial_alpha_digest}
        self.validate()

    def _counts(self):
        return {'W_updates': self.step, 'alpha_updates': self.alpha_updates,
                'B_gradient_evaluations': self.B_gradient_evaluations,
                'A_row_exposures': self.batch_A*self.step,
                'B_row_exposures': self.batch_B*self.B_gradient_evaluations,
                'weight_backward_calls': self.step, 'architecture_gradient_calls': self.B_gradient_evaluations}

    def validate(self):
        expected = max(0, self.step-self.warmup)
        require(self.B_gradient_evaluations == expected and self.alpha_updates == (expected if self.arm == 'L' else 0), 'Actual warmup/role counters')
        require(self.counts == self._counts(), 'All exposure counters exact')
        self._validate_model()
        validate_adam(self.optimizerW, self.W, self.step, .001, (.9, .999))
        validate_adam(self.optimizerA, self.alpha, self.alpha_updates, .0003, (.5, .999))
        if self.arm == 'U':
            require(digest(self.alpha) == self.initial_alpha_digest, 'Uniform alpha never changes')

    def computational_state(self):
        return {'model': cpu_tree(self.model.state_dict()), 'optimizerW': cpu_tree(self.optimizerW.state_dict()),
                'optimizerA': cpu_tree(self.optimizerA.state_dict()), 'RNG': rng_state(),
                'sampler_A': self.sampler_A.get_state().clone(), 'sampler_B': self.sampler_B.get_state().clone(),
                'step': self.step, 'alpha_updates': self.alpha_updates,
                'B_gradient_evaluations': self.B_gradient_evaluations, 'counts': copy.deepcopy(self.counts)}

    def snapshot(self):
        self.validate()
        s = {'schema': SCHEMA, 'immutable': copy.deepcopy(self.immutable), 'runtime': copy.deepcopy(self.runtime),
             'statistics_digest': self.statistics_digest, 'computational_state': self.computational_state()}
        s['complete_state_sha256'] = digest(s)
        return s

    def restore(self, snapshot, from_step):
        c = checked_snapshot(snapshot, SCHEMA)
        require(snapshot['immutable'] == self.immutable and snapshot['runtime'] == self.runtime, 'Exact roles/recipe/source/runtime')
        require(snapshot['statistics_digest'] == self.statistics_digest, 'Exact A-only statistics')
        require(c['step'] == from_step <= self.max_updates, 'Actual completed origin, independent new cap')
        self.model.load_state_dict(c['model'], strict=True)
        self.optimizerW.load_state_dict(c['optimizerW']); self.optimizerA.load_state_dict(c['optimizerA'])
        self.sampler_A.set_state(c['sampler_A']); self.sampler_B.set_state(c['sampler_B'])
        self.step = c['step']; self.alpha_updates = c['alpha_updates']; self.B_gradient_evaluations = c['B_gradient_evaluations']
        self.counts = copy.deepcopy(c['counts']); restore_rng(c['RNG'], self.device)
        self.validate()
        require(digest(self.computational_state()) == digest(c), 'Both Adam/all RNG/samplers/model exact')

    def update(self):
        require(self.step < self.max_updates, 'Explicit finite cap exhausted')
        self.model.train()
        alpha_event = {'performed': False}
        if self.step >= self.warmup:
            bi = torch.randint(len(self.xB), (self.batch_B,), generator=self.sampler_B)
            before_w = digest(self.W); before_wo = digest(self.optimizerW.state_dict()); before_stats = digest(self.buffers())
            before_a = digest(self.alpha); before_ao = digest(self.optimizerA.state_dict())
            pB = self.model(self.xB[bi.to(self.device)], detach_alpha=False)
            lossB = ((pB-self.yB[bi.to(self.device)]).abs()/self.model.fit_units).mean()
            require(bool(torch.isfinite(lossB)), 'Finite physical B risk')
            gradients = torch.autograd.grad(lossB, self.alpha, create_graph=False)
            require(all(bool(torch.isfinite(g).all()) for g in gradients), 'Finite alpha gradient')
            if self.arm == 'L':
                self.optimizerA.zero_grad(set_to_none=True)
                for parameter, g in zip(self.alpha, gradients): parameter.grad = g.detach()
                self.optimizerA.step(); self.alpha_updates += 1
            else:
                require(digest(self.alpha) == before_a and digest(self.optimizerA.state_dict()) == before_ao, 'Discarded U gradient changes no alpha state')
            self.B_gradient_evaluations += 1
            require(digest(self.W) == before_w and digest(self.optimizerW.state_dict()) == before_wo and digest(self.buffers()) == before_stats,
                    'Alpha step cannot update W, W moments or A statistics')
            alpha_event = {'performed': True, 'applied': self.arm == 'L', 'B_MAE_FIT_units': float(lossB.detach()),
                           'alpha_gradient_norm': norm(gradients), 'B_indices_sha256': digest(bi),
                           'W_and_moments_and_statistics_unchanged': True, 'alpha_clipped': False}
        ai = torch.randint(len(self.xA), (self.batch_A,), generator=self.sampler_A)
        before_a = digest(self.alpha); before_ao = digest(self.optimizerA.state_dict()); before_stats = digest(self.buffers())
        self.optimizerW.zero_grad(set_to_none=True)
        pA = self.model(self.xA[ai.to(self.device)], detach_alpha=True)
        lossA = ((pA-self.yA[ai.to(self.device)]).abs()/self.model.fit_units).mean()
        require(bool(torch.isfinite(lossA)), 'Finite physical A risk')
        lossA.backward()
        require(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in self.W), 'Every W gradient finite')
        raw_norm = norm([p.grad for p in self.W])
        torch.nn.utils.clip_grad_norm_(self.W, 5.)
        self.optimizerW.step(); self.step += 1; self.counts = self._counts()
        require(digest(self.alpha) == before_a and digest(self.optimizerA.state_dict()) == before_ao and digest(self.buffers()) == before_stats,
                'W step cannot update alpha, alpha moments or A statistics')
        self.validate()
        return {'step': self.step, 'arm': self.arm, 'A_MAE_FIT_units': float(lossA.detach()),
                'W_gradient_norm_before_clip': raw_norm, 'A_indices_sha256': digest(ai),
                'alpha_event': alpha_event, 'alpha_and_moments_and_statistics_unchanged_by_W': True,
                'counts': copy.deepcopy(self.counts)}

    def evaluate_AB(self):
        before = digest(self.computational_state())
        pa = self.predict(self.xA); pb = self.predict(self.xB)
        result = {'A': physical_metric(self.yA, pa), 'B': physical_metric(self.yB, pb),
                  'A_risk_A_units': float(((pa-self.yA.cpu()).abs()/self.model.fit_units.cpu()).mean()),
                  'B_risk_A_units': float(((pb-self.yB.cpu()).abs()/self.model.fit_units.cpu()).mean()),
                  'A_rows': len(self.xA), 'B_rows': len(self.xB), 'B_is_search_selection_not_independent_validation': True}
        if hasattr(self.model, 'diagnostics'):
            with torch.no_grad(): result['diagnostics_A'] = self.model.diagnostics(self.xA)
        require(digest(self.computational_state()) == before, 'A/B evaluation changes no state')
        return result


class HardEngine(_Common):
    def __init__(self, fullfit, graph, config, binding, device='cuda', max_updates=2000):
        require(isinstance(config, dict) and isinstance(binding, dict) and bool(binding), 'Explicit frozen hard admission')
        require(type(max_updates) is int and max_updates >= 0, 'Explicit independent hard cap')
        self.device = torch.device(device); self.max_updates = max_updates
        self.config = copy.deepcopy(config); self.graph = copy.deepcopy(graph); self.seed = int(config.get('seed', 742))
        require(self.seed == 742, 'Common fresh graph seed')
        seed_all(self.seed, self.device)
        # All-FIT statistics are built anew; never load a supernet state or alpha.
        self.model = create_hard_model(fullfit, graph, config, shared_initial_tensors=None).to(device=self.device, dtype=torch.float32)
        self.W = list(self.model.parameters())
        require(self.W and all(p.requires_grad for p in self.W), 'Every hard graph tensor actively trained')
        self.optimizerW = torch.optim.Adam(self.W, lr=.001, betas=(.9, .999), weight_decay=0., foreach=False, fused=False)
        self.optimizer = self.optimizerW
        self.x = torch.as_tensor(fullfit['raw22'], dtype=torch.float32, device=self.device).detach().clone()
        self.y = torch.as_tensor(fullfit['targets'], dtype=torch.float32, device=self.device).detach().clone()
        require(self.x.shape == (len(self.y), 22) and self.y.shape[1:] == (2,) and bool((self.y > 0).all()), 'Full lawful FIT')
        self.ids = list(map(str, fullfit['ids'])); require(len(self.ids) == len(set(self.ids)) == len(self.x), 'Full FIT ordered IDs')
        self.row_generator = torch.Generator(device='cpu').manual_seed(self.seed)
        self.step = 0; self.counts = self._counts(); self.runtime = runtime_identity(self.device)
        self.statistics_digest = digest(self.buffers())
        self.initial_parameter_digest = digest({n:p for n,p in self.model.named_parameters()})
        self.immutable = {'config': copy.deepcopy(config), 'binding': copy.deepcopy(binding), 'graph': copy.deepcopy(graph),
            'FIT_features': digest(self.x), 'FIT_targets': digest(self.y), 'ordered_FIT_ids': digest(self.ids),
            'feature_names': list(fullfit['feature_names']), 'initial_parameter_digest': self.initial_parameter_digest,
            'fresh_training_no_supernet_state': True, 'seed': self.seed}
        self.validate()

    def _counts(self):
        return {'W_updates': self.step, 'updates': self.step, 'FIT_row_exposures': 128*self.step,
                'weight_backward_calls': self.step, 'alpha_updates': 0}

    def validate(self):
        self._validate_model(); require(self.counts == self._counts(), 'Fresh hard counters')
        validate_adam(self.optimizerW, self.W, self.step, .001, (.9, .999))

    def computational_state(self):
        return {'model': cpu_tree(self.model.state_dict()), 'optimizerW': cpu_tree(self.optimizerW.state_dict()),
                'RNG': rng_state(), 'row_generator': self.row_generator.get_state().clone(),
                'step': self.step, 'counts': copy.deepcopy(self.counts)}

    def snapshot(self):
        self.validate()
        s = {'schema': HARD_SCHEMA, 'immutable': copy.deepcopy(self.immutable), 'runtime': copy.deepcopy(self.runtime),
             'statistics_digest': self.statistics_digest, 'computational_state': self.computational_state()}
        s['complete_state_sha256'] = digest(s); return s

    def restore(self, snapshot, from_step):
        c = checked_snapshot(snapshot, HARD_SCHEMA)
        require(snapshot['immutable'] == self.immutable and snapshot['runtime'] == self.runtime, 'Exact fresh graph/source/recipe/runtime')
        require(snapshot['statistics_digest'] == self.statistics_digest and c['step'] == from_step <= self.max_updates, 'Exact graph statistics/step')
        self.model.load_state_dict(c['model'], strict=True); self.optimizerW.load_state_dict(c['optimizerW'])
        self.row_generator.set_state(c['row_generator']); self.step = c['step']; self.counts = copy.deepcopy(c['counts'])
        restore_rng(c['RNG'], self.device); self.validate()
        require(digest(self.computational_state()) == digest(c), 'Fresh hard complete resume exact')

    def update(self):
        require(self.step < self.max_updates, 'Hard finite cap exhausted')
        self.model.train(); idx = torch.randint(len(self.x), (128,), generator=self.row_generator)
        take = idx.to(self.device); self.optimizerW.zero_grad(set_to_none=True)
        pred = self.model(self.x[take]); loss = ((pred-self.y[take]).abs()/self.model.fit_units).mean()
        require(bool(torch.isfinite(loss)), 'Finite original-unit hard risk')
        loss.backward(); require(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in self.W), 'All selected hard tensors have gradients')
        ng = norm([p.grad for p in self.W]); torch.nn.utils.clip_grad_norm_(self.W, 5.)
        self.optimizerW.step(); self.step += 1; self.counts = self._counts(); self.validate()
        return {'step': self.step, 'MAE_FIT_units': float(loss.detach()), 'W_gradient_norm_before_clip': ng,
                'batch_indices_sha256': digest(idx), 'counts': copy.deepcopy(self.counts)}

    def evaluate_FIT(self):
        before = digest(self.computational_state()); p = self.predict(self.x)
        result = {'FIT': physical_metric(self.y, p), 'FIT_risk_units': float(((p-self.y.cpu()).abs()/self.model.fit_units.cpu()).mean())}
        if hasattr(self.model, 'diagnostics'):
            with torch.no_grad(): result['diagnostics'] = self.model.diagnostics(self.x)
        require(digest(self.computational_state()) == before, 'Hard FIT evaluation leaves state unchanged')
        return result

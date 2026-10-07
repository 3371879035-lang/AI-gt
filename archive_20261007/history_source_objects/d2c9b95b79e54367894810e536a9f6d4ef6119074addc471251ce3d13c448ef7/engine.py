"""Finite FIT-only staged GAM engine; no autonomous phase admission or scheduling.

Complete same-phase recovery includes optimizer, all RNGs and row sampling state.
Parent loading for an explicitly admitted new phase resets optimizer and sampling.
"""
from __future__ import annotations
import copy
import random
import numpy as np
import torch
from model import create_model
from state_tools import cpu_tree, digest, rng_state, restore_rng, runtime_identity, grad_group_norm, require


SCHEMA = 'staged_gam_complete_checkpoint_v1'


def checked_checkpoint(snapshot):
    require(snapshot.get('schema') == SCHEMA, 'Checkpoint schema')
    require(digest({k: v for k, v in snapshot.items() if k != 'complete_state_sha256'}) ==
            snapshot.get('complete_state_sha256'), 'Complete checkpoint digest')
    return snapshot['computational_state']


class Engine:
    def __init__(self, fit, config, binding, device='cuda', max_updates=500, parent=None):
        require(isinstance(config, dict) and isinstance(binding, dict) and bool(binding), 'Explicit recipe and source/data/role binding')
        require(type(max_updates) is int and max_updates >= 0, 'Explicit finite endpoint')
        self.config = copy.deepcopy(config)
        self.phase = config.get('phase', 'main')
        self.arm = config.get('arm', 'M')
        require((self.phase == 'main' and self.arm == 'M') or
                (self.phase == 'pair' and self.arm in ('P', 'C')), 'Explicit phase/arm')
        require('seed' in config, 'Seed must be supplied by the frozen recipe')
        self.seed = int(config['seed'])
        self.batch_size = int(config.get('batch_size', config.get('batch', 128)))
        self.lr = float(config.get('lr', .001))
        self.weight_decay = float(config.get('weight_decay', 0.))
        self.clip = float(config.get('clip', config.get('clip_norm', 5.)))
        require(self.batch_size == 128 and self.lr == .001 and self.weight_decay == 0. and self.clip == 5., 'Frozen Adam recipe')
        require(config.get('optimizer', 'Adam').lower() == 'adam', 'Adam, not AdamW')
        self.device = torch.device(device)
        require(self.device.type in ('cpu', 'cuda'), 'CPU or CUDA')
        self.max_updates = max_updates
        random.seed(self.seed); np.random.seed(self.seed); torch.manual_seed(self.seed)
        if self.device.type == 'cuda': torch.cuda.manual_seed_all(self.seed)
        torch.use_deterministic_algorithms(True)
        self.x = torch.as_tensor(fit['raw22'], dtype=torch.float32, device=self.device).detach().clone()
        self.y = torch.as_tensor(fit['targets'], dtype=torch.float32, device=self.device).detach().clone()
        require(self.x.ndim == 2 and self.x.shape[1] == 22 and len(self.x) > 0, 'FIT raw22')
        require(self.y.shape == (len(self.x), 2) and bool(torch.isfinite(self.x).all()) and bool(torch.isfinite(self.y).all()), 'Finite FIT dimensions')
        ids = [str(v) for v in fit['ids']]
        require(len(ids) == len(self.x) == len(set(ids)), 'Ordered unique FIT IDs')
        names = list(fit['feature_names'])
        self.fit_identity = {'FIT_raw22': digest(self.x), 'FIT_targets': digest(self.y),
                             'ordered_FIT_ids': digest(ids), 'feature_names': names}
        model_config = copy.deepcopy(config)
        # Start from the main phase so parent learned mains define pair centers.
        if parent is not None: model_config['phase'] = 'main'
        self.model = create_model(fit, model_config).to(device=self.device, dtype=torch.float32)
        self.parent_lineage = None
        if parent is not None:
            p = checked_checkpoint(parent)
            require(parent['immutable']['fit_identity'] == self.fit_identity, 'Parent must have identical FIT rows, targets and features')
            require(parent['immutable']['phase'] != self.phase, 'Same-phase continuation must use restore, not fresh optimizer')
            require(parent['immutable']['phase'] == 'main' and self.phase == 'pair', 'Only explicitly admitted main-to-pair transition')
            self.model.load_state_dict(p['model'], strict=True)
            self.parent_lineage = {'complete_state_sha256': parent['complete_state_sha256'], 'phase': parent['immutable']['phase'], 'step': p['step']}
        self.model.set_phase(self.phase)
        self.active = [(name, p) for name, p in self.model.named_parameters() if p.requires_grad]
        require(bool(self.active), 'Active parameters required')
        self.optimizer = torch.optim.Adam([p for _, p in self.active], lr=self.lr,
                                           weight_decay=self.weight_decay, foreach=False, fused=False)
        self.row_generator = torch.Generator(device='cpu').manual_seed(self.seed)
        self.immutable = {'config': copy.deepcopy(self.config), 'scope_binding': copy.deepcopy(binding),
                          'phase': self.phase, 'arm': self.arm, 'seed': self.seed,
                          'fit_identity': self.fit_identity, 'active_parameter_names': [n for n, _ in self.active],
                          'parent_lineage': copy.deepcopy(self.parent_lineage)}
        self.statistics_digest = digest(self.buffers())
        self.frozen_parameters_digest = digest(self.frozen_parameters())
        self.runtime = runtime_identity(self.device)
        self.step = 0
        self.counts = self._counts()
        self.validate()

    def _counts(self):
        return {'updates': self.step, 'FIT_row_exposures': self.batch_size * self.step,
                'parameter_backward_calls': self.step}

    def buffers(self):
        return {n: v for n, v in self.model.named_buffers()}

    def frozen_parameters(self):
        return {n: p for n, p in self.model.named_parameters() if not p.requires_grad}

    def validate(self):
        require(self.counts == self._counts(), 'Actual phase-local update counters')
        require(digest(self.buffers()) == self.statistics_digest, 'Frozen FIT statistics, phase and centers')
        require(digest(self.frozen_parameters()) == self.frozen_parameters_digest, 'Frozen inactive parameters')
        active = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
        require([n for n, _ in active] == self.immutable['active_parameter_names'], 'Active parameter set')
        require(len(self.optimizer.param_groups) == 1, 'Single active Adam group')
        group = self.optimizer.param_groups[0]
        require(len(group['params']) == len(active) and all(a is b for a, (_, b) in zip(group['params'], active)), 'Optimizer active objects only')
        require(group['lr'] == self.lr and group['weight_decay'] == 0. and group['foreach'] is False and group['fused'] is False, 'Frozen Adam settings')
        require(all(bool(torch.isfinite(p).all()) for p in self.model.parameters()), 'Finite model')
        for _, p in active:
            state = self.optimizer.state.get(p, {})
            if self.step == 0:
                require(not state, 'No inherited optimizer moments for new phase')
                continue
            require(set(state) == {'step', 'exp_avg', 'exp_avg_sq'} and float(state['step']) == self.step, 'Active Adam ages')
            for key in ('exp_avg', 'exp_avg_sq'):
                v = state[key]
                require(v.shape == p.shape and v.device == p.device and bool(torch.isfinite(v).all()), 'Finite colocated moments')

    def computational_state(self):
        return {'model': cpu_tree(self.model.state_dict()), 'optimizer': cpu_tree(self.optimizer.state_dict()),
                'RNG': rng_state(), 'row_generator': self.row_generator.get_state().clone(),
                'step': self.step, 'counts': copy.deepcopy(self.counts)}

    def snapshot(self):
        self.validate()
        snapshot = {'schema': SCHEMA, 'immutable': copy.deepcopy(self.immutable),
                    'runtime': copy.deepcopy(self.runtime), 'statistics_digest': self.statistics_digest,
                    'frozen_parameters_digest': self.frozen_parameters_digest,
                    'computational_state': self.computational_state()}
        snapshot['complete_state_sha256'] = digest(snapshot)
        return snapshot

    def restore(self, snapshot, from_step):
        c = checked_checkpoint(snapshot)
        require(snapshot['immutable'] == self.immutable and snapshot['runtime'] == self.runtime, 'Exact source/FIT/recipe/phase/runtime')
        require(type(from_step) is int and c['step'] == from_step <= self.max_updates, 'Actual completed origin')
        require(snapshot['statistics_digest'] == self.statistics_digest and
                snapshot['frozen_parameters_digest'] == self.frozen_parameters_digest, 'Expected frozen state')
        self.model.load_state_dict(c['model'], strict=True)
        self.optimizer.load_state_dict(c['optimizer'])
        self.row_generator.set_state(c['row_generator'])
        self.step = c['step']; self.counts = copy.deepcopy(c['counts'])
        restore_rng(c['RNG'], self.device)
        self.validate()
        require(digest(self.computational_state()) == digest(c), 'All model/optimizer/RNG/sampler state exact')

    def update(self):
        require(self.step < self.max_updates, 'Explicit finite endpoint exhausted')
        self.model.train()
        idx = torch.randint(len(self.x), (self.batch_size,), generator=self.row_generator)
        take = idx.to(self.device)
        self.optimizer.zero_grad(set_to_none=True)
        terms = self.model.loss_terms(self.x[take], self.y[take], self.phase, self.arm)
        require(all(k in terms for k in ('loss', 'mae', 'clarity')), 'Declared loss fields')
        require(all(v.numel() == 1 and bool(torch.isfinite(v).all()) for v in (terms[k] for k in ('loss', 'mae', 'clarity'))), 'Finite scalar objective')
        terms['loss'].backward()
        require(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for _, p in self.active), 'Every active parameter has finite actual gradient')
        grads = {}
        for name, p in self.active:
            group = name.split('.')[0]
            grads.setdefault(group, []).append(p)
        gradient_groups = {n: grad_group_norm(p) for n, p in grads.items()}
        norm = float(torch.nn.utils.clip_grad_norm_([p for _, p in self.active], self.clip))
        require(np.isfinite(norm), 'Finite gradient norm')
        self.optimizer.step()
        self.step += 1; self.counts = self._counts()
        self.validate()
        return {'step': self.step, 'phase': self.phase, 'arm': self.arm,
                'objective': float(terms['loss'].detach()), 'MAE_FIT_units': float(terms['mae'].detach()),
                'clarity': float(terms['clarity'].detach()), 'gradient_norm': norm,
                'gradient_groups': gradient_groups, 'batch_indices_sha256': digest(idx),
                'counts': copy.deepcopy(self.counts)}

    def predict(self, raw22, batch_size=128):
        require(type(batch_size) is int and batch_size > 0, 'Decode batch size')
        before = digest(self.computational_state())
        x = torch.as_tensor(raw22, dtype=torch.float32, device=self.device)
        require(x.ndim == 2 and x.shape[1] == 22 and bool(torch.isfinite(x).all()), 'Query features only')
        training = self.model.training
        try:
            self.model.eval()
            with torch.inference_mode():
                y = torch.cat([self.model(x[s:s + batch_size]).cpu() for s in range(0, len(x), batch_size)]) if len(x) else torch.empty((0, 2), dtype=torch.float32)
        finally:
            self.model.train(training)
        require(y.shape == (len(x), 2) and bool(torch.isfinite(y).all()), 'Finite physical double-target decode')
        require(digest(self.computational_state()) == before, 'Query decode cannot mutate state/RNG/sampler')
        return y

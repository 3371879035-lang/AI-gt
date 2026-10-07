"""FIT-only category-compatible vicinal risk; no query-derived synthetic rows.

Warm risk interpolates measured own-FIT residuals, NOT the full T2 baseline at
an invented furnace event. Real inference retains the actual restored formula.
"""
import copy
import hashlib
import numpy as np
import torch
from torch import nn
from warm_model import WarmT2, FieldExpert
import sequential_model as cold
from honest_model import metric


def compatible_partners(raw, rng):
    raw = np.asarray(raw, dtype=float)
    if raw.ndim != 2 or raw.shape[1] != 22 or not np.isfinite(raw).all():
        raise ValueError('Only finite own-FIT official22 rows')
    indices = np.arange(len(raw))
    partner = indices.copy()
    for category in np.unique(raw[:, 21]):
        rows = indices[raw[:, 21] == category]
        partner[rows] = rng.permutation(rows)
    return partner


def mix_rows(raw, targets, rng, baseline=None, partners=None, lambdas=None):
    """The caller passes a FIT minibatch, never a query pool or row labels for routing."""
    raw = np.asarray(raw, dtype=float)
    targets = np.asarray(targets, dtype=float)
    if raw.ndim != 2 or raw.shape[1] != 22 or not np.isfinite(raw).all():
        raise ValueError('Raw official22 FIT shape')
    n = len(raw)
    if targets.shape[0] != n or not np.isfinite(targets).all():
        raise ValueError('FIT target shape')
    partners = compatible_partners(raw, rng) if partners is None else np.asarray(partners)
    if partners.shape != (n,) or partners.dtype.kind not in 'iu' or np.any(partners < 0) or np.any(partners >= n):
        raise ValueError('FIT partner indices')
    if not np.array_equal(raw[:, 21], raw[partners, 21]):
        raise ValueError('Partners must preserve spout category')
    lam = rng.uniform(size=n) if lambdas is None else np.broadcast_to(np.asarray(lambdas, float), (n,)).copy()
    if not np.isfinite(lam).all() or np.any(lam < 0) or np.any(lam > 1):
        raise ValueError('Convex coefficients')
    identity = partners == np.arange(n)

    def blend(a):
        weight = lam.reshape((n,) + (1,) * (a.ndim-1))
        b = weight*a + (1-weight)*a[partners]
        # Degenerate interpolation preserves the actual endpoint, bit for bit.
        b[identity | (lam == 1)] = a[identity | (lam == 1)]
        b[lam == 0] = a[partners[lam == 0]]
        return b

    mixed = blend(raw)
    mixed[:, 21] = raw[:, 21]
    target = blend(targets)
    base = None
    if baseline is not None:
        baseline = np.asarray(baseline, float)
        if baseline.shape != (n,) or not np.isfinite(baseline).all():
            raise ValueError('Own-FIT scalar Time offset')
        base = blend(baseline)
    h = hashlib.sha256(partners.tobytes()+lam.tobytes()).hexdigest()
    summary = dict(FIT_rows=n, lambda_mean=float(lam.mean()), lambda_min=float(lam.min()),
                   lambda_max=float(lam.max()), partner_changed_fraction=float(np.mean(~identity)),
                   mixed_raw_RMS=float(np.sqrt(np.mean((mixed-raw)**2))),
                   category_preserved_exact=True, pair_state_sha256=h,
                   only_supplied_FIT_rows=True)
    return mixed, target, base, summary


def tensor_hash(module):
    return cold.state_hash(module.state_dict())


def delta_prediction(delta):
    return .25*delta[:, 6] - .25*delta[:, 0] + .5*delta[:, :6].mean(1)


class PairWarm(WarmT2):
    def fit(self, x, y, selection=None, fixed=None, seed=0):
        x = self._x(x)
        y = np.asarray(y, float)
        if y.shape != (len(x), 2) or not np.isfinite(y).all() or np.any(y <= 0):
            raise ValueError('Own-FIT positive targets')
        if not hasattr(self, 'capsule'):
            raise ValueError('Audited own-FIT capsule required')
        risk = self.cfg.get('risk', 'mixup')
        if risk not in ('mixup', 'endpoint'):
            raise ValueError('Finite pair risk')
        maximum = int(self.cfg.get('max_steps', 16) if fixed is None else fixed)
        if not 0 <= maximum <= 16:
            raise ValueError('Finite16 macroepochs')
        active = None if fixed is not None else selection
        if active is not None:
            sx, sy = active
            sx = self._x(sx)
            sy = np.asarray(sy, float)
            if sy.shape != (len(sx), 2) or not np.isfinite(sy).all() or (sy <= 0).any():
                raise ValueError('Selection metric only')
        torch.manual_seed(int(seed))
        torch.use_deterministic_algorithms(True)
        self.models = nn.ModuleList([FieldExpert(c, self.kind) for c in self.capsule['experts']])
        self.references = nn.ModuleList([FieldExpert(c, 'continue') for c in self.capsule['experts']])
        for p in self.references.parameters():
            p.requires_grad_(False)
        reference_hash = tensor_hash(self.references)
        self.time_floor = float(y[:, 1].mean()*1e-5)
        self.chosen_steps = 0
        encoded = [m.encode(x[:, :22]) for m in self.models]
        with torch.no_grad():
            if float(self._delta(encoded).abs().max()) != 0:
                raise ValueError('Actual initial T2 function must be exact')
        units = float(y[:, 1].mean())
        optimizer = torch.optim.AdamW(self.models.parameters(), lr=.0003, weight_decay=.003)
        # The separate interpolation RNG never changes actual ordinary minibatch order.
        order_rng = np.random.default_rng(int(seed))
        pair_rng = np.random.default_rng(int(seed)+27001)
        curves, events = [], []
        chosen = maximum
        best = -float('inf')
        saved = None

        def checkpoint(epoch):
            nonlocal best, chosen, saved
            p = self._predict(x, epoch)
            d = self._inference_delta(x)
            row = dict(step=epoch, training=metric(y, p), kind=self.kind,
                       new_state_norm=sum(m.new_state_norm() for m in self.models),
                       mean_expert_delta_RMS=float(np.sqrt(np.mean(d*d))),
                       topology_changes_hidden_representation=self.kind != 'continue',
                       FIT_base_in_sample_own_FIT_not_OOF=True,
                       exact_start_function_preserved=True, old_Iron_unchanged=True,
                       risk=risk, cumulative_updates=len(events),
                       cumulative_FIT_rows=sum(e['FIT_rows'] for e in events),
                       reference_unchanged=tensor_hash(self.references) == reference_hash,
                       actual_parameter_sha256=tensor_hash(self.models),
                       floor_fraction=float(np.mean(p[:, 1] <= self.time_floor)))
            if active is not None:
                row['selection'] = metric(sy, self._predict(sx, epoch))
                row['train_selection_score_gap'] = row['training']['score']-row['selection']['score']
                if row['selection']['score'] > best:
                    best = row['selection']['score']
                    chosen = epoch
                    saved = copy.deepcopy(self.models.state_dict())
            curves.append(row)

        checkpoint(0)
        for epoch in range(1, maximum+1):
            order = order_rng.permutation(len(x))
            for start in range(0, len(x), 256):
                ix = order[start:start+256]
                raw, target, base, detail = mix_rows(x[ix, :22], y[ix, 1], pair_rng,
                                                   baseline=x[ix, 23],
                                                   lambdas=1. if risk == 'endpoint' else None)
                # Product features are recomputed inside each expert after raw mixing.
                d = self._delta([m.encode(raw) for m in self.models])
                target = torch.tensor(target, dtype=torch.float64)
                base = torch.tensor(base, dtype=torch.float64)
                # Keep the actual ordinary endpoint arithmetic order exactly.
                prediction = base + .25*d[:, 6] - .25*d[:, 0] + .5*d[:, :6].mean(1)
                loss = torch.abs(prediction-target).mean()/units
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite pair risk')
                optimizer.zero_grad()
                loss.backward()
                norm = float(torch.nn.utils.clip_grad_norm_(self.models.parameters(), 1.))
                optimizer.step()
                events.append(dict(epoch=epoch, update=len(events)+1, FIT_only=True,
                                   normalized_pair_MAE=float(loss.detach()), gradient_norm_before_clip=norm,
                                   **detail))
            if epoch in (2, 4, 8, 12, 16) or epoch == maximum:
                checkpoint(epoch)
        if tensor_hash(self.references) != reference_hash:
            raise ValueError('Frozen same-FIT reference changed')
        if saved is not None:
            self.models.load_state_dict(saved)
        self.chosen_steps = chosen
        return dict(steps=int(chosen), curves=curves, stage_events=events,
                    parameters=dict(trainable=sum(p.numel() for p in self.models.parameters()),
                                    frozen_reference=sum(p.numel() for p in self.references.parameters()),
                                    parent_identity=self.capsule['parent_identity'], private_fitted_states_not_public=True),
                    fixed_ignores_selection=fixed is not None, query_truth_in_optimizer=False,
                    residual_map_interpolation_not_full_parent_at_virtual_input=True)


class PairDirect(cold.Model):
    def fit(self, x, y, selection=None, fixed=None, seed=20261002):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if x.shape != (len(y), 24) or y.shape != (len(x), 2) or (y <= 0).any() or not np.isfinite(y).all():
            raise ValueError('FIT shape/target')
        c = self.config
        if c['origin'] != 'direct' or c['mode'] != 'uniform' or c['risk'] not in ('mixup', 'endpoint'):
            raise ValueError('Fixed independent uniform direct origin')
        torch.manual_seed(seed)
        self.center = x[:, :22].mean(0)
        self.scale = np.maximum(x[:, :22].std(0), 1e-8)
        self.unit = y.mean(0)
        self.baseline = np.median(y, axis=0)
        self.net = cold.SequentialNet(2, 'uniform', c['width'], c['decision'], c['decision_steps'], c['gamma'])
        initial = {n: v.detach().clone() for n, v in self.net.state_dict().items()}
        self.initial_state_sha256 = cold.state_hash(initial)
        self.preprocessing_sha256 = hashlib.sha256(self.center.tobytes()+self.scale.tobytes()+self.unit.tobytes()+self.baseline.tobytes()).hexdigest()
        tx = self.transform(x)
        ty = torch.tensor((y-self.baseline)/self.unit, dtype=cold.DTYPE)
        budget = c['max_steps'] if fixed is None else int(fixed)
        if not 0 <= budget <= c['max_steps']:
            raise ValueError('Frozen completed step')
        checkpoints = set(c['checkpoints']) if fixed is None else {0, budget}
        with torch.no_grad():
            initial_masks = self.net(tx)[1].detach().clone()
        curves, events = [], []
        best, chosen, selected = -float('inf'), 0, initial
        pair_rng = np.random.default_rng(int(seed)+27001)

        def record(step):
            nonlocal best, chosen, selected
            self.net.eval()
            with torch.no_grad():
                z, m, p, a = self.net(tx)
            pred = self.decode(x, z.numpy())
            ent = -(m*torch.log(m.clamp_min(1e-12))).sum(-1).mean()
            row = dict(step=step, training=cold.metric(y, pred), normalized_MAE=float((z-ty).abs().mean()),
                       mask_entropy=float(ent), mask_support_mean=float((m > 0).sum(-1).double().mean()),
                       mask_motion_RMS=float((m-initial_masks).square().mean().sqrt()),
                       prior_min=float(p.min()), prior_max=float(p.max()), feature_state_RMS=float(a.square().mean().sqrt()),
                       floor_fraction=float(np.mean(pred <= 1e-6)), initial_parameter_sha256=self.initial_state_sha256,
                       preprocessing_sha256=self.preprocessing_sha256, actual_parameter_sha256=cold.state_hash(self.net.state_dict()),
                       parameters_RMS_motion=float(torch.cat([(v-initial[n]).flatten() for n, v in self.net.state_dict().items()]).square().mean().sqrt()),
                       risk=c['risk'], cumulative_optimizer_updates=len(events))
            if fixed is None and selection is not None:
                row['selection'] = cold.metric(np.asarray(selection[1]), self.predict(selection[0]))
                score = row['selection']['score']
            else:
                score = step
            curves.append(row)
            if score > best:
                best, chosen = score, step
                selected = {n: v.detach().clone() for n, v in self.net.state_dict().items()}

        record(0)
        opt = torch.optim.AdamW(self.net.parameters(), lr=c['lr'], weight_decay=c['weight_decay'])
        for step in range(1, budget+1):
            raw, target, _, detail = mix_rows(x[:, :22], y, pair_rng, lambdas=1. if c['risk'] == 'endpoint' else None)
            mixed_x = self.transform(raw)
            mixed_y = torch.tensor((target-self.baseline)/self.unit, dtype=cold.DTYPE)
            self.net.train()
            opt.zero_grad(set_to_none=True)
            z, m, _, _ = self.net(mixed_x)
            mae = (z-mixed_y).abs().mean()
            ent = -(m*torch.log(m.clamp_min(1e-12))).sum(-1).mean()
            loss = mae+c['entropy_coefficient']*ent
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite interpolation objective')
            loss.backward()
            if any(v.grad is not None and not torch.isfinite(v.grad).all() for v in self.net.parameters()):
                raise ValueError('Nonfinite gradient')
            shared_grad = torch.cat([v.grad.flatten() for n, v in self.net.named_parameters() if n.startswith('shared') and v.grad is not None]).norm()
            opt.step()
            events.append(dict(step=step, FIT_only=True, FIT_loss=float(loss.detach()),
                               normalized_pair_MAE=float(mae.detach()), shared_gradient_norm=float(shared_grad),
                               gradient_clipped=False, **detail))
            if step in checkpoints or step == budget:
                record(step)
        self.net.load_state_dict(selected)
        self.net.eval()
        self.steps = chosen
        return dict(steps=chosen, parameters=sum(v.numel() for v in self.net.parameters()), curves=curves, stage_events=events)


def recommended_configs():
    warm = [dict(id=name, method='pair_warm', kind=kind, max_steps=16, risk='mixup')
            for name, kind in [('M_continue', 'continue'), ('M_field_expand', 'expand')]]
    c = next(c for c in cold.recommended_configs() if c['id'] == 'S_direct_uniform')
    return warm+[dict(c, id='M_direct_uniform', method='pair_direct', risk='mixup')]


def create(config):
    if config['method'] == 'pair_warm':
        return PairWarm(config)
    if config['method'] == 'pair_direct':
        return PairDirect(config)
    raise ValueError('Finite interpolation grammar')

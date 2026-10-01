"""Scale-conditioned, first-order ASAM for lawful own-FIT T2 states.

The immutable original implementation supplies arithmetic and preprocessing.
This file changes the training risk, not the labels or the prediction formula.
"""
import copy
import time
import numpy as np
import torch
from torch import nn
from warm_model import WarmT2, FieldExpert
from honest_model import metric


def risk_update(parameters, optimizer, closure, mode='sam', rho=.05):
    """One SAM update or two ordinary updates on the same FIT minibatch.

Restore tensor copies before the optimizer consumes the second gradient.
The perturbation is detached: no derivative through the first gradient.
"""
    params = [p for p in parameters if p.requires_grad]
    if mode not in ('sam', 'two_step', 'asam') or not np.isfinite(rho) or rho < 0:
        raise ValueError('Invalid finite neighborhood risk')
    start = time.monotonic()
    optimizer.zero_grad()
    first = closure()
    if not torch.isfinite(first):
        raise FloatingPointError('Nonfinite first FIT loss')
    first.backward()
    norm = torch.sqrt(sum(p.grad.detach().double().square().sum() for p in params if p.grad is not None))
    if not torch.isfinite(norm):
        raise FloatingPointError('Nonfinite first gradient')
    perturbation_norm = 0.
    if mode in ('sam', 'asam'):
        originals = [p.detach().clone() for p in params]
        scales = [(p.detach().abs()+.01) if mode=='asam' else torch.ones_like(p) for p in params]
        geometry_norm = torch.sqrt(sum((scale.double()*p.grad.detach().double()).square().sum() for p,scale in zip(params,scales) if p.grad is not None))
        try:
            squares = 0.
            normalized_squares = 0.
            with torch.no_grad():
                if float(norm) > 0 and rho > 0:
                    for p, scale in zip(params,scales):
                        if p.grad is not None:
                            delta = scale.square()*p.grad.detach() * (rho / float(geometry_norm))
                            squares += float(delta.double().square().sum())
                            normalized_squares += float((delta.double()/scale.double()).square().sum())
                            p.add_(delta)
            perturbation_norm = float(np.sqrt(squares))
            optimizer.zero_grad()
            second = closure()
            if not torch.isfinite(second):
                raise FloatingPointError('Nonfinite neighbor FIT loss')
            second.backward()
        finally:
            with torch.no_grad():
                for p, original in zip(params, originals):
                    p.copy_(original)
        restored_exact = all(torch.equal(p.detach(), old) for p, old in zip(params, originals))
        if not restored_exact:
            raise ValueError('Perturbation was not restored exactly')
        second_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.))
        optimizer.step()
        steps = 1
    else:
        torch.nn.utils.clip_grad_norm_(params, 1.)
        optimizer.step()
        optimizer.zero_grad()
        second = closure()
        if not torch.isfinite(second):
            raise FloatingPointError('Nonfinite second ordinary FIT loss')
        second.backward()
        second_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.))
        optimizer.step()
        restored_exact = True
        steps = 2
    normalized_neighborhood_radius = perturbation_norm if mode!='asam' else float(np.sqrt(normalized_squares))
    return dict(normalized_neighborhood_radius=normalized_neighborhood_radius,first_loss=float(first.detach()), second_loss=float(second.detach()),
                first_gradient_norm=float(norm), second_gradient_norm_before_clip=second_norm,
                perturbation_norm=perturbation_norm, exact_restore=restored_exact,
                optimizer_steps=steps, FIT_forward_backward_passes=2,
                elapsed_seconds=time.monotonic()-start)


class NeighborhoodT2(WarmT2):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.risk = cfg['risk']
        if self.risk not in ('sam', 'two_step', 'asam'):
            raise ValueError('Unknown risk mechanism')
        self.rho = float(cfg.get('rho', .05))
        if self.rho != .05:
            raise ValueError('This finite experiment uses one preregistered radius')

    def fit(self, x, y, selection=None, fixed=None, seed=0):
        x = self._x(x)
        y = np.asarray(y, float)
        if y.shape != (len(x), 2) or not np.isfinite(y).all() or np.any(y <= 0):
            raise ValueError('Invalid FIT targets')
        if not hasattr(self, 'capsule'):
            raise ValueError('Approved own-FIT checkpoint binding required')
        maximum = int(self.cfg.get('max_steps', 16) if fixed is None else fixed)
        if maximum < 0 or maximum > 16:
            raise ValueError('Finite16-macro-epoch budget')
        active = None if fixed is not None else selection
        if active is not None:
            sx, sy = active
            sx = self._x(sx)
            sy = np.asarray(sy, float)
            if sy.shape != (len(sx), 2) or not np.isfinite(sy).all() or np.any(sy <= 0):
                raise ValueError('Invalid selection metric')
        torch.manual_seed(int(seed))
        torch.use_deterministic_algorithms(True)
        self.models = nn.ModuleList([FieldExpert(c, self.kind) for c in self.capsule['experts']])
        self.references = nn.ModuleList([FieldExpert(c, 'continue') for c in self.capsule['experts']])
        for p in self.references.parameters():
            p.requires_grad_(False)
        self.time_floor = float(y[:, 1].mean()*1e-5)
        self.chosen_steps = 0
        encoded = [m.encode(x[:, :22]) for m in self.models]
        with torch.no_grad():
            initial = self._delta(encoded)
        if float(initial.abs().max()) != 0:
            raise ValueError('Starting function differs from actual T2')
        targets = torch.tensor(y[:, 1], dtype=torch.float64)
        base = torch.tensor(x[:, 23], dtype=torch.float64)
        units = float(y[:, 1].mean())
        optimizer = torch.optim.AdamW(self.models.parameters(), lr=.0003, weight_decay=.003)
        order_rng = np.random.default_rng(int(seed))
        curves = []
        chosen = maximum
        best = -float('inf')
        saved = None
        cumulative_updates = 0
        cumulative_passes = 0
        epoch_rows = []

        def checkpoint(epoch):
            nonlocal best, chosen, saved
            p = self._predict(x, epoch)
            d = self._inference_delta(x)
            row = dict(step=epoch, training=metric(y, p), kind=self.kind, risk=self.risk,
                       rho_fixed=self.rho, new_state_norm=sum(m.new_state_norm() for m in self.models),
                       mean_expert_delta_RMS=float(np.sqrt(np.mean(d*d))),
                       FIT_base_in_sample_own_FIT_not_OOF=True,
                       exact_start_function_preserved=True, old_Iron_unchanged=True,
                       cumulative_optimizer_updates=cumulative_updates,
                       cumulative_FIT_forward_backward_passes=cumulative_passes,
                       finite_macro_epochs_not_equal_optimizer_updates=True,
                       FIT_floor_fraction=float(np.mean(p[:, 1] <= self.time_floor)))
            if epoch_rows:
                for key in ('first_loss', 'second_loss', 'first_gradient_norm',
                            'second_gradient_norm_before_clip', 'perturbation_norm','normalized_neighborhood_radius'):
                    row['epoch_'+key] = float(np.mean([r[key] for r in epoch_rows]))
                row['all_perturbations_restored_exact'] = all(r['exact_restore'] for r in epoch_rows)
                row['epoch_optimizer_seconds'] = sum(r['elapsed_seconds'] for r in epoch_rows)
            if active is not None:
                row['selection'] = metric(sy, self._predict(sx, epoch))
                row['train_selection_score_gap'] = row['training']['score'] - row['selection']['score']
                if row['selection']['score'] > best:
                    best = row['selection']['score']
                    chosen = epoch
                    saved = copy.deepcopy(self.models.state_dict())
            curves.append(row)

        checkpoint(0)
        for epoch in range(1, maximum+1):
            order = order_rng.permutation(len(x))
            epoch_rows = []
            for start in range(0, len(x), 256):
                ix = order[start:start+256]
                def closure():
                    d = self._delta([z[ix] for z in encoded])
                    prediction = base[ix]+.25*d[:, 6]-.25*d[:, 0]+.5*d[:, :6].mean(1)
                    return torch.mean(torch.abs(prediction-targets[ix]))/units
                info = risk_update(self.models.parameters(), optimizer, closure, self.risk, self.rho)
                epoch_rows.append(info)
                cumulative_updates += info['optimizer_steps']
                cumulative_passes += info['FIT_forward_backward_passes']
            if epoch in (2, 4, 8, 12, 16) or epoch == maximum:
                checkpoint(epoch)
        if saved is not None:
            self.models.load_state_dict(saved)
        self.chosen_steps = chosen
        return dict(steps=int(chosen), curves=curves,
                    parameters=dict(trainable=sum(p.numel() for p in self.models.parameters()),
                                    frozen_reference=sum(p.numel() for p in self.references.parameters()),
                                    parent_identity=self.capsule['parent_identity'],
                                    private_fitted_states_not_public=True),
                    fixed_ignores_selection=fixed is not None,
                    query_truth_in_optimizer=False, own_FIT_parent_supplied_by_caller=True,
                    no_external_weights=True, risk=self.risk, primary_first_order_approximation=True)


def create(cfg):
    return NeighborhoodT2(cfg)


def recommended_configs():
    return [dict(id=name, method='risk_t2', kind=kind, risk=risk, rho=.05, max_steps=16)
            for name, kind, risk in [('S_continue', 'continue', 'sam'),
                                     ('S_field_expand', 'expand', 'sam'),
                                     ('E_continue', 'continue', 'two_step'),
                                     ('E_field_expand', 'expand', 'two_step')]]

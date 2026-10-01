"""Shallow-network boosting with optional full corrective optimization.

Inspired by GrowNet (arXiv:2002.07971), independently implemented for two
positive targets. Not an exact paper reproduction. No external weights/data.
The GP starting function, if enabled, is trained on FIT and thereafter frozen.
"""
import os
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
import copy
import math
import numpy as np
import torch
from torch import nn
torch.set_num_threads(1)


def metric(y, p):
    w = np.abs(np.asarray(y, float) - np.asarray(p, float)).sum(0) / np.abs(y).sum(0)
    return {'wmape_iron': float(w[0]), 'wmape_time': float(w[1]),
            'score': float(100. - 50. * w.sum())}


class WeakNetwork(nn.Module):
    def __init__(self, features, width, has_previous):
        super().__init__()
        self.first = nn.Linear(features + (width if has_previous else 0), width)
        self.second = nn.Linear(width, width)
        self.head = nn.Linear(width, 2)
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.bias.zero_()

    def forward(self, x, previous=None):
        if previous is not None:
            x = torch.cat((x, previous), -1)
        h = nn.functional.silu(self.first(x))
        h = nn.functional.silu(self.second(h))
        return self.head(h), h


class GrowNetInspired:
    def __init__(self, cfg):
        self.cfg = dict(cfg)

    def _x(self, x):
        z = (np.asarray(x, np.float64) - self.center) / self.scale
        if not np.isfinite(z).all():
            raise ValueError('Nonfinite feature input')
        return np.clip(z, -8, 8).astype(np.float32)

    def _latent_numpy(self, p):
        logs = np.log(np.maximum(p, 1e-12) / self.units)
        return np.column_stack((logs[:, 0] - self.coupling * logs[:, 1], logs[:, 1]))

    def _starting_latent(self, x):
        if self.gp is not None:
            return self._latent_numpy(self.gp.predict(np.asarray(x, np.float64))).astype(np.float32)
        z = self._x(x).astype(np.float64)
        return (np.column_stack((np.ones(len(x)), z)) @ self.affine).astype(np.float32)

    def _decode_tensor(self, latent):
        logs = torch.stack((latent[:, 0] + self.coupling * latent[:, 1], latent[:, 1]), -1)
        return torch.exp(logs.clamp(-6, 6)) * self.unit_tensor

    def _ensemble(self, x, nets=None):
        previous, total = None, torch.zeros((len(x), 2), dtype=x.dtype)
        for net in (self.nets if nets is None else nets):
            delta, previous = net(x, previous)
            total = total + self.shrinkage * delta
        return total, previous

    def _optim_epochs(self, parameters, epochs, objective, rng, n, lr):
        optimizer = torch.optim.AdamW(parameters, lr=lr,
                                      weight_decay=float(self.cfg.get('weight_decay', .0005)))
        batch = int(self.cfg.get('batch_size', 128))
        losses = []
        for _epoch in range(epochs):
            for ids in np.array_split(rng.permutation(n), max(1, math.ceil(n / batch))):
                loss = objective(ids)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Weak-network objective is not finite')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(parameters, 3.)
                optimizer.step()
                losses.append(float(loss.detach()))
        return float(np.mean(losses)) if losses else None

    def fit(self, x, y, selection=None, fixed=None, seed=0):
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        if x.ndim != 2 or y.shape != (len(x), 2) or len(x) < 3:
            raise ValueError('FIT features and two positive targets required')
        if not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(y <= 0):
            raise ValueError('Finite features and positive FIT targets required')
        self.center, self.scale = x.mean(0), np.maximum(x.std(0), 1e-6)
        self.units, self.gp, self.coupling = y.mean(0), None, 0.
        self.unit_tensor = torch.tensor(self.units, dtype=torch.float32)
        self.shrinkage = float(self.cfg.get('shrinkage', .35))
        if not 0 < self.shrinkage <= 1:
            raise ValueError('shrinkage must be in (0,1]')
        base = self.cfg.get('base', 'affine')
        if base == 'gp':
            from legacy_kernel import JointKernel
            self.gp = JointKernel(dict(kernel='imq', order=2, log_link=True, coupling='learned'))
            # The complete GP basis/weights/noise/coupling are FIT trained.
            # No selection data, outcomes, or imported all-data teacher is used.
            self.gp.fit(x, y, selection=None,
                        fixed=int(self.cfg.get('base_steps', 100)), seed=int(seed))
            self.coupling = float(self.gp.coupler.detach().clamp(-1, 2))
        elif base not in ('affine', 'constant'):
            raise ValueError('base must be affine, constant, or gp')
        target = self._latent_numpy(y)
        if base != 'gp':
            a = np.column_stack((np.ones(len(x)), self._x(x).astype(np.float64)))
            penalty = np.eye(a.shape[1]) * .25
            penalty[0, 0] = 1e-8
            self.affine = np.linalg.solve(a.T @ a + penalty, a.T @ target)
            if base == 'constant':
                self.affine[1:] = 0
                self.affine[0] = target.mean(0)
        # Starting GP predictions are computed once on FIT; correction never
        # differentiates through them or changes the GP posterior.
        fit_start = self._starting_latent(x)
        xx, start, tt = map(torch.tensor, (self._x(x), fit_start, target.astype(np.float32)))
        yy = torch.tensor(y, dtype=torch.float32)
        self.nets = nn.ModuleList()
        active_selection = None if fixed is not None else selection
        selection_x = selection_y = selection_start = None
        if active_selection is not None:
            sx, sy = map(np.asarray, active_selection)
            if sy.shape != (len(sx), 2) or not np.isfinite(sx).all() or not np.isfinite(sy).all() or np.any(sy <= 0):
                raise ValueError('Invalid selection arrays')
            selection_x = torch.tensor(self._x(sx))
            selection_y = sy.astype(np.float64)
            selection_start = torch.tensor(self._starting_latent(sx))
        stages = int(fixed) if fixed is not None else int(self.cfg.get('max_stages', 5))
        if not 0 <= stages <= 12:
            raise ValueError('Frozen stages must be in 0..12')
        width = int(self.cfg.get('width', 32))
        weak_epochs = int(self.cfg.get('weak_epochs', 35))
        corrective_epochs = int(self.cfg.get('corrective_epochs', 12))
        corrective = bool(self.cfg.get('corrective', False))
        curves, best_score, best_nets, chosen = [], -np.inf, None, stages

        def checkpoint(stage, weak_loss=None, corrective_loss=None, old_weights_delta=None):
            nonlocal best_score, best_nets, chosen
            self.nets.eval()
            with torch.inference_mode():
                prediction = self.gp.predict(x) if stage == 0 and self.gp is not None else self._decode_tensor(start + self._ensemble(xx)[0]).numpy()
                row = {'step': int(stage), 'training': metric(y, prediction), 'selection': None,
                       'weak_training_objective': weak_loss, 'corrective_training_objective': corrective_loss,
                       'global_corrective_old_weights_l2_change': old_weights_delta,
                       'weak_learners': len(self.nets), 'base_frozen': True}
                if active_selection is not None:
                    sp = self.gp.predict(sx) if stage == 0 and self.gp is not None else self._decode_tensor(selection_start + self._ensemble(selection_x)[0]).numpy()
                    row['selection'] = metric(selection_y, sp)
                    row['train_selection_score_gap'] = row['training']['score'] - row['selection']['score']
                    if row['selection']['score'] > best_score:
                        best_score, chosen, best_nets = row['selection']['score'], stage, copy.deepcopy(self.nets)
            curves.append(row)

        checkpoint(0)
        for stage in range(1, stages + 1):
            self.nets.eval()
            with torch.no_grad():
                current, previous = self._ensemble(xx)
                residual = (tt - start - current).detach()
                previous = None if previous is None else previous.detach()
            net = WeakNetwork(x.shape[1], width, previous is not None)
            net.train()
            def weak_objective(ids):
                delta, _ = net(xx[ids], None if previous is None else previous[ids])
                return (delta - residual[ids]).square().mean()
            weak_loss = self._optim_epochs(list(net.parameters()), weak_epochs,
                                           weak_objective, rng, len(x), .003)
            self.nets.append(net)
            corrective_loss = old_delta = None
            if corrective and corrective_epochs:
                before = [p.detach().clone() for old in list(self.nets)[:-1] for p in old.parameters()]
                self.nets.train()
                parameters = list(self.nets.parameters())
                def corrective_objective(ids):
                    latent = start[ids] + self._ensemble(xx[ids])[0]
                    if self.cfg.get('corrective_loss', 'latent_mse') == 'wmape':
                        error = (self._decode_tensor(latent) - yy[ids]) / self.unit_tensor
                        return (torch.sqrt(error.square() + .002 ** 2) - .002).mean()
                    return (latent - tt[ids]).square().mean()
                corrective_loss = self._optim_epochs(parameters, corrective_epochs,
                                                       corrective_objective, rng, len(x), .001)
                after = [p.detach() for old in list(self.nets)[:-1] for p in old.parameters()]
                old_delta = float(torch.sqrt(sum((a-b).square().sum() for a, b in zip(after, before)))) if before else 0.
            checkpoint(stage, weak_loss, corrective_loss, old_delta)
        if active_selection is not None:
            self.nets = best_nets
        self.nets.eval()
        self.steps = int(chosen)
        weak_parameters = sum(p.numel() for p in self.nets.parameters())
        base_parameters = int(self.affine.size) if self.gp is None else (
            sum(p.numel() for net in self.gp.nets for p in net.parameters())
            + sum(c.numel() for c in self.gp.coefs) + self.gp.coupler.numel())
        self.history = {'steps': self.steps, 'curves': curves,
                        'parameters': weak_parameters + base_parameters,
                        'weak_parameters': weak_parameters, 'frozen_base_parameters': base_parameters,
                        'base': base, 'base_steps': self.cfg.get('base_steps', 100) if base == 'gp' else None,
                        'coupling': self.coupling, 'weak_epochs_per_stage': weak_epochs,
                        'corrective_epochs_per_stage': corrective_epochs if corrective else 0,
                        'selection_used': active_selection is not None,
                        'selection_labels_enter_optimizer': False,
                        'fixed_is_stage_count_not_epoch': True,
                        'base_frozen_during_weak_training_and_correction': True}
        return self.history

    def predict(self, x):
        if self.gp is not None and len(self.nets) == 0:
            # Original base control and a selected stage-zero fallback preserve
            # the historical GP prediction exactly, without log/float32 drift.
            return self.gp.predict(np.asarray(x, np.float64))
        self.nets.eval()
        with torch.inference_mode():
            z = torch.tensor(self._x(x))
            starting = torch.tensor(self._starting_latent(x))
            p = self._decode_tensor(starting + self._ensemble(z)[0]).numpy().astype(np.float64)
        if p.shape != (len(x), 2) or not np.isfinite(p).all() or np.any(p <= 0):
            raise FloatingPointError('Invalid positive two-target prediction')
        return p


def create(cfg):
    return GrowNetInspired(cfg)


def suggested_configs():
    common = dict(width=32, weak_epochs=35, corrective_epochs=12, max_stages=5, batch_size=128)
    return [dict(common, id='G_affine_stagewise', base='affine', corrective=False),
            dict(common, id='G_gp_stagewise', base='gp', corrective=False),
            dict(common, id='G_gp_corrective', base='gp', corrective=True),
            dict(common, id='G_gp_corrective_wmape', base='gp', corrective=True, corrective_loss='wmape')]

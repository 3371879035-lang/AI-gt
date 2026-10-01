"""Input-only two-target residual function priors over an audited T2 baseline.

x[:, :22] are official fields; x[:, 22:24] must be lawful row-excluded
FIT / FIT-trained query T2 predictions supplied by an audited caller. This
module cannot prove their provenance and never opens a dataset or teacher.
"""
from __future__ import annotations
import os
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
import copy
import math
import numpy as np
import torch
from torch import nn
from torch.func import functional_call, jacrev, vmap
torch.set_num_threads(1)


def metric(y, prediction):
    y = np.asarray(y, float)
    p = np.asarray(prediction, float)
    w = np.abs(y - p).sum(0) / np.abs(y).sum(0)
    return dict(wmape_iron=float(w[0]), wmape_time=float(w[1]),
                score=float(100. - 50. * w.sum()))


def validate_input(x):
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[1] != 24 or not np.isfinite(x).all():
        raise ValueError('Input must be finite n-by-24 official fields plus two audited T2 predictions')
    if np.any(x[:, -2:] <= 0):
        raise ValueError('Both supplied baseline predictions must be positive')
    return x


class RandomTeacher(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.hidden = nn.Sequential(nn.Linear(24, width), nn.Tanh(),
                                    nn.Linear(width, width), nn.Tanh())
        self.head = nn.Linear(width, 2)
        with torch.no_grad():
            self.head.weight.mul_(.1)
            self.head.bias.zero_()
        self.double()

    def forward(self, x):
        return self.head(self.hidden(x))


def parameter_jacobian(teacher, z, scope, chunk=64):
    if scope not in ('head', 'full'):
        raise ValueError('Unknown random tangent scope')
    parameters = dict(teacher.named_parameters())
    names = [name for name in parameters if scope == 'full' or name.startswith('head.')]

    def single(current, row):
        return functional_call(teacher, current, (row.unsqueeze(0),))[0]

    transform = jacrev(single, argnums=0)
    pieces = []
    for start in range(0, len(z), chunk):
        part = vmap(transform, in_dims=(None, 0))(parameters, z[start:start + chunk])
        pieces.append(torch.cat([part[name].flatten(2) for name in names], -1).detach())
    return torch.cat(pieces, 0)


class T2ResidualPrior:
    def __init__(self, cfg):
        self.cfg = dict(cfg)
        self.method = cfg.get('method', 'random_head')
        if self.method not in ('t2_control', 'random_head', 'random_full', 'imq_function'):
            raise ValueError('Undeclared T2 residual function prior')

    def _conditioning(self, x):
        # FIT units only; no query labels, anonymous IDs or file lookups.
        x = validate_input(x)
        return np.column_stack((np.asarray(x[:, :22], float), np.log(x[:, -2:] / self.units)))

    def _standard(self, x):
        return torch.tensor(np.clip((self._conditioning(x) - self.center) / self.scale, -8., 8.),
                            dtype=torch.float64)

    def _raw_features(self, z):
        if self.method in ('random_head', 'random_full'):
            return parameter_jacobian(self.teacher, z, 'head' if self.method == 'random_head' else 'full')
        distances = z.unsqueeze(-1) - self.knots.unsqueeze(0)
        basis = (1. + .6 * distances.square()).rsqrt() / math.sqrt(6.)
        columns = [basis.flatten(1), torch.ones((len(z), 1), dtype=torch.float64) * .4]
        for a, b in self.pairs:
            # Six fixed low-rank pair products rather than a full tensor grid.
            columns.append(basis[:, a] * basis[:, b])
        basis = torch.cat(columns, 1)
        output = torch.zeros((len(z), 2, 2 * basis.shape[1]), dtype=torch.float64)
        output[:, 0, :basis.shape[1]] = basis
        output[:, 1, basis.shape[1]:] = basis
        return output

    def _features(self, x):
        return self._raw_features(self._standard(x)) / self.feature_norm

    def _posterior(self, features, target):
        phi = features.reshape(-1, features.shape[-1]) * self.log_amplitude.exp().clamp(.0001, .25)
        t = target.reshape(-1)
        variance = self.log_noise.exp().clamp(.012, .3).square().repeat(len(features))
        precision = torch.eye(phi.shape[1], dtype=torch.float64) + phi.T @ (phi / variance[:, None])
        chol = torch.linalg.cholesky(precision)
        rhs = phi.T @ (t / variance)
        coef = torch.cholesky_solve(rhs[:, None], chol)[:, 0]
        quadratic = (t.square() / variance).sum() - rhs @ coef
        logdet = torch.log(variance).sum() + 2. * torch.log(chol.diag()).sum()
        # Exact Gaussian linear-model objective conditional on the frozen
        # random/FIT-feature prior; no noisy FIT-trained residual teacher.
        objective = .5 * (quadratic + logdet) / len(t)
        objective += .0001 * (self.log_amplitude - math.log(.025)).square()
        return objective, coef

    def _decode(self, feature, base):
        with torch.no_grad():
            phi = feature.reshape(-1, feature.shape[-1])
            correction = (phi @ self.coef * self.log_amplitude.exp().clamp(.0001, .25)).reshape(-1, 2)
            correction = correction.clamp(-1., 1.).numpy()
        return np.asarray(base, float) * np.exp(correction)

    def fit(self, x, y, selection=None, fixed=None, seed=0):
        x = validate_input(x)
        y = np.asarray(y, float)
        if y.shape != (len(x), 2) or len(x) < 3 or not np.isfinite(y).all() or np.any(y <= 0):
            raise ValueError('FIT needs finite positive y[n,2], n>=3')
        self.units = y.mean(0)
        self.active = False
        active_selection = None if fixed is not None else selection
        steps = int(fixed if fixed is not None else self.cfg.get('max_steps', 60))
        if not 0 <= steps <= 100:
            raise ValueError('Residual posterior budget must be within 0..100')
        base = x[:, -2:].copy()
        target = torch.tensor(np.log(y) - np.log(np.asarray(base, float)), dtype=torch.float64)
        provenance = dict(baseline_provenance_checked_by_model=False,
                          supplied_baseline_requires_row_excluded_FIT=True,
                          query_baseline_must_use_FIT_only_teacher=True,
                          no_teacher_or_data_files_read=True)
        if self.method == 't2_control':
            row = dict(step=0, training=metric(y, base), parent_control=True, residual_active=False)
            if active_selection is not None:
                sx, sy = active_selection[:2]
                row['selection'] = metric(sy, validate_input(sx)[:, -2:])
            return dict(steps=0, curves=[row], parameters=0, fixed_ignores_selection=fixed is not None,
                        selection_labels_in_optimizer=False, method=self.method, **provenance)
        conditioned = self._conditioning(x)
        self.center, self.scale = conditioned.mean(0), np.maximum(conditioned.std(0), 1e-6)
        torch.manual_seed(int(seed) + 6719)
        z = self._standard(x)
        if self.method in ('random_head', 'random_full'):
            width = int(self.cfg.get('width', 12))
            if not 1 <= width <= 32:
                raise ValueError('Random tangent width is bounded at 1..32')
            self.teacher = RandomTeacher(width).eval()
            teacher_parameters = sum(p.numel() for p in self.teacher.parameters())
        else:
            self.knots = torch.quantile(z, torch.tensor([.04, .224, .408, .592, .776, .96], dtype=z.dtype), dim=0).T
            # Prior fields are explicit historical priors, not label-selected
            # discoveries. The final pair conditions on legal T2 predictions.
            self.pairs = [(0, 3), (19, 17), (11, 16), (5, 17), (10, 20), (9, 20), (22, 23)]
            teacher_parameters = 0
        features = self._raw_features(z)
        self.feature_norm = max(float(torch.sqrt(features.square().sum(-1).mean())), 1e-8)
        features = features / self.feature_norm
        self.log_amplitude = nn.Parameter(torch.tensor(math.log(.025), dtype=torch.float64))
        fit_std = target.std(0).clamp(.015, .12)
        self.log_noise = nn.Parameter(fit_std.log())
        optimizer = torch.optim.Adam([self.log_amplitude, self.log_noise], lr=.025)
        self.coef = torch.zeros(features.shape[-1], dtype=torch.float64)
        if active_selection is not None:
            sx, sy = active_selection[:2]
            sx = validate_input(sx)
            selection_features, selection_base = self._features(sx), sx[:, -2:].copy()
        else:
            sx = sy = selection_features = selection_base = None
        curves, chosen, best, best_score = [], steps, None, -float('inf')

        def checkpoint(step, objective=None):
            nonlocal chosen, best, best_score
            prediction = base if not self.active else self._decode(features, base)
            row = dict(step=step, training=metric(y, prediction), residual_active=self.active,
                       parent_control=not self.active, fit_marginal_objective=objective,
                       posterior_amp=float(self.log_amplitude.exp().detach()),
                       residual_noise_std=self.log_noise.exp().detach().tolist(),
                       residual_fit_target_mean=target.mean(0).tolist(),
                       posterior_coef_l2=float(self.coef.square().sum()),
                       prior=self.method, baseline_source='caller_supplied_audited_T2')
            if active_selection is not None:
                sp = selection_base if not self.active else self._decode(selection_features, selection_base)
                row['selection'] = metric(sy, sp)
                row['train_selection_score_gap'] = row['training']['score'] - row['selection']['score']
                if row['selection']['score'] > best_score:
                    best_score, chosen = row['selection']['score'], step
                    best = copy.deepcopy((self.coef, self.log_amplitude.detach(), self.log_noise.detach(), self.active))
            curves.append(row)

        checkpoint(0)
        for step in range(1, steps + 1):
            optimizer.zero_grad()
            objective, _ = self._posterior(features, target)
            if not torch.isfinite(objective):
                raise FloatingPointError('Residual evidence is nonfinite')
            objective.backward()
            nn.utils.clip_grad_norm_([self.log_amplitude, self.log_noise], 3.)
            optimizer.step()
            if step % 10 == 0 or step == steps:
                with torch.no_grad():
                    objective, self.coef = self._posterior(features, target)
                    self.coef = self.coef.detach().clone()
                    self.active = True
                checkpoint(step, float(objective))
        if best is not None:
            self.coef, amp, noise, self.active = best
            with torch.no_grad():
                self.log_amplitude.copy_(amp)
                self.log_noise.copy_(noise)
        return dict(steps=chosen, curves=curves,
                    parameters=teacher_parameters + self.coef.numel() + 3,
                    random_teacher_parameters=teacher_parameters, posterior_coefficients=self.coef.numel(),
                    trainable_posterior_hyperparameters=3, method=self.method,
                    target='two_target_log_y_minus_log_supplied_T2', teacher_fit_steps=0,
                    selection_labels_in_optimizer=False, fixed_ignores_selection=fixed is not None,
                    **provenance)

    def predict(self, x):
        x = validate_input(x)
        if not self.active:
            # Keep both exact values and dtype for the actual T2 control.
            return x[:, -2:].copy()
        p = self._decode(self._features(x), x[:, -2:])
        if not np.isfinite(p).all() or np.any(p <= 0):
            raise FloatingPointError('Residual decode must be finite and positive')
        return p


def create(cfg):
    return T2ResidualPrior(cfg)


def recommended_configs():
    common = dict(width=12, max_steps=60)
    return [dict(common, id='TR_actual_T2', method='t2_control'),
            dict(common, id='TR_random_head', method='random_head'),
            dict(common, id='TR_random_full', method='random_full'),
            dict(common, id='TR_imq_function', method='imq_function')]

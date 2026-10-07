"""Empirical parameter-tangent function priors around lawful FIT-only teachers.

This is a finite empirical kernel, NOT an infinite-width NTK reproduction.
Conditioned on the frozen parameter-Jacobian features, the coefficient solve
and Gaussian marginal likelihood are exact for the declared linear model.
The empirical features themselves may depend on FIT labels, as disclosed.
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
from legacy_kernel import JointKernel

torch.set_num_threads(1)


def metric(y, p):
    wmape = np.abs(np.asarray(y, float) - np.asarray(p, float)).sum(0) / np.abs(y).sum(0)
    return dict(wmape_iron=float(wmape[0]), wmape_time=float(wmape[1]),
                score=float(100. - 50. * wmape.sum()))


class TangentTeacher(nn.Module):
    def __init__(self, d, width):
        super().__init__()
        self.hidden = nn.Sequential(nn.Linear(d, width), nn.Tanh(),
                                    nn.Linear(width, width), nn.Tanh())
        self.head = nn.Linear(width, 2)
        with torch.no_grad():
            self.head.weight.mul_(.1)
            self.head.bias.zero_()
        self.double()

    def forward(self, x):
        return self.head(self.hidden(x))


def parameter_jacobian(teacher, x, scope='full', chunk=64):
    """Derivative of two latent outputs w.r.t. PARAMETER coordinates.

    Crucially this is not the earlier input-sensitivity retrieval metric.
    Return (rows, 2, parameter_features). No target argument is accepted.
    """
    if scope not in ('head', 'full'):
        raise ValueError('Jacobian scope must be head or full')
    parameters = dict(teacher.named_parameters())
    names = [name for name in parameters if scope == 'full' or name.startswith('head.')]

    def single(current, row):
        return functional_call(teacher, current, (row.unsqueeze(0),))[0]

    transform = jacrev(single, argnums=0)
    output = []
    for start in range(0, len(x), chunk):
        part = vmap(transform, in_dims=(None, 0))(parameters, x[start:start + chunk])
        output.append(torch.cat([part[name].flatten(2) for name in names], -1).detach())
    return torch.cat(output, 0)


class TangentFunction:
    def __init__(self, cfg):
        self.cfg = dict(cfg)
        self.scope = cfg.get('scope', 'full')
        self.teacher_kind = cfg.get('teacher', 'random')
        if self.scope not in ('head', 'full') or self.teacher_kind not in ('random', 'fit'):
            raise ValueError('Undeclared teacher or tangent scope')

    def _standard(self, x):
        x = np.asarray(x, float)
        return torch.tensor(np.clip((x - self.center) / self.scale, -8., 8.), dtype=torch.float64)

    def _logs(self, p):
        raw = np.log(np.asarray(p, float) / self.units)
        return np.column_stack((raw[:, 0] - self.coupling * raw[:, 1], raw[:, 1]))

    def _features(self, x):
        jac = parameter_jacobian(self.teacher, self._standard(x), self.scope)
        return jac / self.jacobian_norm

    def _posterior(self, features, target):
        # Vector-output function covariance is Phi_i Phi_j^T. Shared hidden
        # parameter columns create actual cross-output blocks for scope=full.
        phi = features.reshape(-1, features.shape[-1]) * self.log_amplitude.exp().clamp(.0001, .25)
        t = target.reshape(-1)
        variance = self.log_noise.exp().clamp(.012, .3).square().repeat(len(features))
        eye = torch.eye(phi.shape[1], dtype=torch.float64)
        precision = eye + phi.T @ (phi / variance[:, None])
        cholesky = torch.linalg.cholesky(precision)
        rhs = phi.T @ (t / variance)
        coefficient = torch.cholesky_solve(rhs[:, None], cholesky)[:, 0]
        quadratic = (t.square() / variance).sum() - rhs @ coefficient
        logdet = torch.log(variance).sum() + 2. * torch.log(cholesky.diag()).sum()
        marginal = .5 * (quadratic + logdet) / len(t)
        prior = .0001 * (self.log_amplitude - math.log(.025)).square()
        return marginal + prior, coefficient, phi @ coefficient

    def fit(self, x, y, selection=None, fixed=None, seed=0):
        x, y = np.asarray(x, float), np.asarray(y, float)
        if x.ndim != 2 or x.shape[1] != 22 or y.shape != (len(x), 2) or len(x) < 3:
            raise ValueError('Expected x[n,22], y[n,2], n>=3')
        if not np.isfinite(x).all() or not np.isfinite(y).all() or (y <= 0).any():
            raise ValueError('FIT values must be finite, and FIT targets positive')
        self.units, self.center, self.scale = y.mean(0), x.mean(0), np.maximum(x.std(0), 1e-6)
        self.base = JointKernel(dict(kernel='imq', order=2, log_link=True, coupling='learned'))
        base_steps = int(self.cfg.get('base_steps', 100))
        if not 0 <= base_steps <= 150:
            raise ValueError('FIT GP period must be frozen within 0..150')
        self.base.fit(x, y, selection=None, fixed=base_steps, seed=int(seed))
        self.coupling = float(self.base.coupler.detach().clamp(-1., 2.))
        residual = torch.tensor(self._logs(y) - self._logs(self.base.predict(x)), dtype=torch.float64)
        torch.manual_seed(int(seed) + 6701)
        self.teacher = TangentTeacher(x.shape[1], int(self.cfg.get('width', 12)))
        standardized = self._standard(x)
        teacher_steps = int(self.cfg.get('teacher_steps', 40)) if self.teacher_kind == 'fit' else 0
        if not 0 <= teacher_steps <= 60:
            raise ValueError('FIT teacher period is frozen within 0..60')
        teacher_curve = []
        if teacher_steps:
            optimizer = torch.optim.Adam(self.teacher.parameters(), lr=.003)
            for step in range(teacher_steps):
                optimizer.zero_grad()
                error = self.teacher(standardized) - residual
                objective = error.square().mean() + .0001 * sum(p.square().mean() for p in self.teacher.parameters())
                objective.backward()
                nn.utils.clip_grad_norm_(self.teacher.parameters(), 2.)
                optimizer.step()
                if step % 10 == 0 or step == teacher_steps - 1:
                    teacher_curve.append(dict(step=step + 1, fit_residual_mse=float(error.square().mean().detach())))
        self.teacher.eval()
        # Derivatives are detached as a frozen empirical function prior.
        feature = parameter_jacobian(self.teacher, standardized, self.scope)
        self.jacobian_norm = max(float(torch.sqrt(feature.square().sum(-1).mean())), 1e-8)
        feature = feature / self.jacobian_norm
        self.log_amplitude = nn.Parameter(torch.tensor(math.log(.025), dtype=torch.float64))
        self.log_noise = nn.Parameter(torch.full((2,), math.log(.045), dtype=torch.float64))
        optimizer = torch.optim.Adam([self.log_amplitude, self.log_noise], lr=.025)
        steps = int(fixed if fixed is not None else self.cfg.get('max_steps', 60))
        if not 0 <= steps <= 100:
            raise ValueError('Posterior hyperparameter budget must be 0..100')
        # A genuine stage-zero base control remains available, with coefficient
        # zero (not a post-hoc mix selected on any outer/test results).
        self.coefficient = torch.zeros(feature.shape[-1], dtype=torch.float64)
        self.active = False
        active_selection = None if fixed is not None else selection
        curves, chosen, best_score, best = [], steps, -float('inf'), None
        if active_selection is not None:
            sx, sy = active_selection[:2]
            selection_feature = self._features(sx)
            selection_base = self._logs(self.base.predict(sx))
        else:
            sx = sy = selection_feature = selection_base = None

        def checkpoint(step, objective=None):
            nonlocal best, best_score, chosen
            train_prediction = self.base.predict(x) if not self.active else self._predict_cached(feature, self._logs(self.base.predict(x)))
            row = dict(step=step, training=metric(y, train_prediction), fit_marginal_objective=objective,
                       function_prior='finite_parameter_jacobian', teacher=self.teacher_kind, scope=self.scope,
                       tangent_active=self.active, amplitude=float(self.log_amplitude.exp().detach()),
                       noise_std=self.log_noise.exp().detach().tolist(),
                       correction_coefficient_l2=float(self.coefficient.square().sum()),
                       fit_teacher_steps=teacher_steps, fit_gp_frozen=True,
                       shared_cross_output_covariance=self.scope == 'full')
            if active_selection is not None:
                sp = self.base.predict(sx) if not self.active else self._predict_cached(selection_feature, selection_base)
                row['selection'] = metric(sy, sp)
                row['train_selection_score_gap'] = row['training']['score'] - row['selection']['score']
                if row['selection']['score'] > best_score:
                    best_score, chosen = row['selection']['score'], step
                    best = copy.deepcopy((self.coefficient, self.log_amplitude.detach(), self.log_noise.detach(), self.active))
            curves.append(row)

        checkpoint(0)
        for step in range(1, steps + 1):
            optimizer.zero_grad()
            objective, _, _ = self._posterior(feature, residual)
            if not torch.isfinite(objective):
                raise FloatingPointError('Tangent marginal objective became nonfinite')
            objective.backward()
            nn.utils.clip_grad_norm_([self.log_amplitude, self.log_noise], 3.)
            optimizer.step()
            if step % 10 == 0 or step == steps:
                with torch.no_grad():
                    objective, self.coefficient, _ = self._posterior(feature, residual)
                    self.coefficient = self.coefficient.detach().clone()
                    self.active = True
                checkpoint(step, float(objective))
        if best is not None:
            self.coefficient, amplitude, noise, self.active = best
            with torch.no_grad():
                self.log_amplitude.copy_(amplitude)
                self.log_noise.copy_(noise)
        self.teacher_curve = teacher_curve
        base_parameters = (sum(p.numel() for net in self.base.nets for p in net.parameters())
                           + sum(c.numel() for c in self.base.coefs) + self.base.coupler.numel())
        teacher_parameters = sum(p.numel() for p in self.teacher.parameters())
        return dict(steps=chosen, curves=curves,
                    parameters=base_parameters + teacher_parameters + self.coefficient.numel() + 3,
                    frozen_base_parameters=base_parameters, teacher_parameters=teacher_parameters,
                    posterior_coefficients=self.coefficient.numel(), trainable_posterior_hyperparameters=3,
                    teacher_curve=teacher_curve, gp_steps=base_steps, teacher_steps=teacher_steps,
                    posterior_budget_semantics='fixed is hyperparameter updates; zero is exact frozen FIT GP',
                    selection_labels_in_optimizer=False, fixed_ignores_selection=fixed is not None,
                    tangent_features_can_depend_on_FIT_labels=self.teacher_kind == 'fit',
                    evidence_is_conditional_on_empirical_frozen_features=True)

    def _predict_cached(self, features, base_latent):
        with torch.no_grad():
            flat = features.reshape(-1, features.shape[-1])
            correction = flat @ self.coefficient * self.log_amplitude.exp().clamp(.0001, .25)
            latent = torch.tensor(base_latent, dtype=torch.float64) + correction.reshape(-1, 2)
            output = torch.stack((latent[:, 0] + self.coupling * latent[:, 1], latent[:, 1]), 1)
            return output.clamp(-3., 3.).exp().numpy() * self.units

    def predict(self, x):
        if not self.active:
            return self.base.predict(np.asarray(x, float))
        prediction = self._predict_cached(self._features(x), self._logs(self.base.predict(x)))
        if prediction.shape != (len(x), 2) or not np.isfinite(prediction).all() or (prediction <= 0).any():
            raise FloatingPointError('Invalid two-target tangent prediction')
        return prediction


class BaseControl(TangentFunction):
    def fit(self, x, y, selection=None, fixed=None, seed=0):
        # A pure actual base has no teacher/Jacobian or new posterior fitting.
        self.base = JointKernel(dict(kernel='imq', order=2, log_link=True, coupling='learned'))
        steps = int(self.cfg.get('base_steps', 100))
        info = self.base.fit(np.asarray(x, float), np.asarray(y, float), selection=None, fixed=steps, seed=seed)
        row = dict(step=0, training=metric(y, self.base.predict(x)), tangent_active=False,
                   fit_gp_frozen=True, control='actual_same_fixed_GP_base')
        if fixed is None and selection is not None:
            row['selection'] = metric(selection[1], self.base.predict(selection[0]))
        self.active = False
        parameters = (sum(p.numel() for net in self.base.nets for p in net.parameters())
                      + sum(c.numel() for c in self.base.coefs) + self.base.coupler.numel())
        return dict(steps=0, curves=[row], parameters=parameters, gp_steps=steps,
                    teacher_steps=0, selection_labels_in_optimizer=False,
                    fixed_ignores_selection=fixed is not None)


def create(cfg):
    return BaseControl(cfg) if cfg.get('method') == 'gp_control' else TangentFunction(cfg)


def recommended_configs():
    shared = dict(base_steps=100, width=12, teacher_steps=40, max_steps=60)
    return [dict(shared, id='TF_actual_GP', method='gp_control', teacher='random', scope='head'),
            dict(shared, id='TF_random_head', method='tangent', teacher='random', scope='head'),
            dict(shared, id='TF_random_parameter', method='tangent', teacher='random', scope='full'),
            dict(shared, id='TF_fit_parameter', method='tangent', teacher='fit', scope='full')]

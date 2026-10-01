"""FIT-only robust functional kernels; no pretrained weights or query outcomes.

The Gaussian control delegates the frozen historical JointKernel. The robust
alternatives use conditional MAP/profile objectives, NOT exact GP evidence.
Selection outcomes are used only after parameter updates to select an epoch.
"""
from __future__ import annotations

import os
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
import copy
import numpy as np
import torch
from torch import nn
from legacy_kernel import FunctionalPrior, JointKernel as LegacyJointKernel

torch.set_num_threads(1)


def metric(y, p):
    error = np.abs(np.asarray(y) - np.asarray(p)).sum(0) / np.abs(y).sum(0)
    return dict(wmape_iron=float(error[0]), wmape_time=float(error[1]),
                score=float(100.0 - 50.0 * error.sum()))


def student_weights(residual, scale, nu=4.0):
    """Student-t conditional MAP IRLS precision, derived from its log density."""
    return (nu + 1.0) / (nu * scale.square() + residual.square())


def robust_posterior(net, z, target, iterations=5, nu=4.0):
    """Five deterministic IRLS steps with a unit Gaussian coefficient prior.

    Each precision update is detached. Differentiation follows the resulting
    weighted normal solves, not an exact marginalized Student-t posterior.
    """
    phi = net(z)
    scale = net.log_noise.exp().clamp(.008, .3)
    eye = torch.eye(phi.shape[1], dtype=phi.dtype, device=phi.device)

    def solve(weights):
        precision = eye + phi.T @ (weights[:, None] * phi)
        chol = torch.linalg.cholesky(precision)
        return torch.cholesky_solve((phi.T @ (weights * target))[:, None], chol)[:, 0]

    coef = solve(torch.ones(len(z), dtype=phi.dtype) / scale.square())
    for _ in range(iterations):
        weights = student_weights((target - phi @ coef).detach(), scale.detach(), nu)
        coef = solve(weights)
    residual = target - phi @ coef
    observation = torch.log(scale) + .5 * (nu + 1.) * torch.log1p(residual.square() / (nu * scale.square()))
    prior = .5 * coef.square().sum() / len(z)
    hyper = .001 * net.log_gamma.square().mean() + .0005 * net.log_amp.square().mean()
    objective = observation.mean() + prior + hyper
    relative_weight = student_weights(residual.detach(), scale.detach(), nu) * scale.detach().square()
    return objective, coef, residual, relative_weight


class GaussianControl:
    """Historical J_learned, including its original 100-step selection trace."""
    def __init__(self, cfg):
        self.cfg = dict(cfg)
        legacy_cfg = dict(cfg, coupling='learned')
        self.model = LegacyJointKernel(legacy_cfg)

    def fit(self, x, y, selection=None, fixed=None, seed=0):
        # The legacy fitter otherwise still selects epochs if fixed is supplied.
        # In fixed mode physically drop that argument while preserving its math.
        result = self.model.fit(x, y, selection=None if fixed is not None else selection,
                                fixed=fixed, seed=seed)
        result['objective_kind'] = 'exact_declared_low_rank_gaussian_marginal_evidence_control'
        result['fixed_ignores_selection'] = fixed is not None
        return result

    def predict(self, x):
        return self.model.predict(x)


class RobustKernel:
    def __init__(self, cfg):
        self.cfg = dict(cfg)
        self.method = cfg.get('method', 'student_joint')
        if self.method not in ('student_joint', 'wmape_decode', 'time_student'):
            raise ValueError('Undeclared robust mechanism')

    def _coupling(self, n):
        return self.coupler.clamp(-1., 2.).expand(n)

    def _latent(self, logs):
        return [logs[:, 0] - self._coupling(len(logs)) * logs[:, 1], logs[:, 1]]

    def _decode_tensor(self, z, coefs):
        latent = torch.stack([net(a) @ c for net, a, c in zip(self.nets, z, coefs)], 1)
        decoded = torch.stack([latent[:, 0] + self._coupling(len(latent)) * latent[:, 1], latent[:, 1]], 1)
        return decoded.clamp(-3., 3.).exp() * self.mean_tensor

    def _profile(self, z, logs):
        objectives, coefs, residuals, weights = [], [], [], []
        for k, (net, a, target) in enumerate(zip(self.nets, z, self._latent(logs))):
            if self.method == 'time_student' and k == 0:
                objective, coef, residual = net.posterior(a, target)
                weight = torch.ones(len(a), dtype=torch.float64)
            else:
                objective, coef, residual, weight = robust_posterior(net, a, target)
            objectives.append(objective)
            coefs.append(coef)
            residuals.append(residual)
            weights.append(weight)
        return sum(objectives) + .02 * (self.coupler - .35).square(), coefs, residuals, weights

    def _capture(self):
        return copy.deepcopy(([n.state_dict() for n in self.nets],
                              [c.detach().clone() for c in self.coefs], self.coupler.detach().clone()))

    def _restore(self, state):
        for net, saved in zip(self.nets, state[0]):
            net.load_state_dict(saved)
        self.coefs = state[1]
        with torch.no_grad():
            self.coupler.copy_(state[2])

    def fit(self, x, y, selection=None, fixed=None, seed=0):
        x, y = np.asarray(x, float), np.asarray(y, float)
        if x.ndim != 2 or x.shape[1] != 22 or y.shape != (len(x), 2):
            raise ValueError('Expected FIT x[n,22], positive FIT y[n,2]')
        if not np.isfinite(x).all() or not np.isfinite(y).all() or (y <= 0).any():
            raise ValueError('Nonfinite input or nonpositive FIT targets')
        torch.manual_seed(seed)
        # fixed refits never even access selection arrays/outcomes.
        active_selection = None if fixed is not None else selection
        steps = int(fixed if fixed is not None else self.cfg.get('max_steps', 100))
        if not 0 <= steps <= 150:
            raise ValueError('This bounded mechanism permits 0..150 optimizer steps')
        self.mean = y.mean(0)
        self.mean_tensor = torch.tensor(self.mean, dtype=torch.float64)
        logs = torch.tensor(np.log(y / self.mean), dtype=torch.float64)
        self.nets = [FunctionalPrior(x, self.cfg, k) for k in range(2)]
        z = [net.standard(x) for net in self.nets]
        self.coupler = nn.Parameter(torch.tensor(.35, dtype=torch.float64))
        self.coefs = [None, None]
        parameters = [p for net in self.nets for p in net.parameters()] + [self.coupler]
        self.direct = self.method == 'wmape_decode'
        if self.direct:
            # Legal FIT-only Gaussian warm start; then change the objective.
            with torch.no_grad():
                self.coefs = [nn.Parameter(net.posterior(a, t)[1].detach().clone())
                              for net, a, t in zip(self.nets, z, self._latent(logs))]
            parameters += self.coefs
        optimizer = torch.optim.Adam(parameters, lr=.006 if self.direct else .01)
        best, best_error, chosen, curves = None, float('inf'), steps, []
        target_tensor = torch.tensor(y, dtype=torch.float64)

        def calculate():
            if not self.direct:
                return self._profile(z, logs)
            predicted = self._decode_tensor(z, self.coefs)
            # Charbonnier approximates absolute error in original units; each
            # task uses its FIT sum of true target values, matching WMAPE scale.
            epsilon = .001 * self.mean_tensor
            error = predicted - target_tensor
            absolute = torch.sqrt(error.square() + epsilon.square()) - epsilon
            objective = .5 * (absolute.sum(0) / target_tensor.sum(0)).sum()
            objective += .0003 * sum(c.square().sum() for c in self.coefs) / len(x)
            objective += .00002 * sum(net.log_gamma.square().mean() for net in self.nets)
            objective += .00002 * (self.coupler - .35).square()
            weights = [epsilon[k] / torch.sqrt(error[:, k].detach().square() + epsilon[k].square()) for k in range(2)]
            return objective, self.coefs, [error[:, k] / self.mean_tensor[k] for k in range(2)], weights

        for step in range(steps + 1):
            if step:
                optimizer.zero_grad()
                objective, _, _, _ = calculate()
                if not torch.isfinite(objective):
                    raise FloatingPointError('Robust objective became nonfinite')
                objective.backward()
                nn.utils.clip_grad_norm_(parameters, 3.)
                optimizer.step()
            if step % 10 == 0 or step == steps:
                with torch.no_grad():
                    objective, coefs, residuals, weights = calculate()
                    if not self.direct:
                        self.coefs = [c.detach().clone() for c in coefs]
                    row = dict(step=step, training=metric(y, self.predict(x)),
                               fit_objective=float(objective),
                               objective_kind=self.method,
                               coupling_mean=float(self.coupler.clamp(-1., 2.)), coupling_std=0.,
                               coefficient_l2=[float(c.square().sum()) for c in self.coefs],
                               noise_std=[float(net.log_noise.exp().clamp(.008, .3)) for net in self.nets],
                               residual_mean_abs=[float(r.abs().mean()) for r in residuals],
                               relative_weight_mean=[float(w.mean()) for w in weights],
                               downweighted_fraction=[float((w < .5).double().mean()) for w in weights])
                if active_selection is not None:
                    sx, sy = active_selection[:2]
                    observed = metric(sy, self.predict(sx))
                    row['selection'] = observed
                    row['train_selection_score_gap'] = row['training']['score'] - observed['score']
                    error = 100. - observed['score']
                    if error < best_error:
                        best_error, chosen, best = error, step, self._capture()
                curves.append(row)
        if best is not None:
            self._restore(best)
        return dict(steps=chosen, curves=curves,
                    parameters=sum(p.numel() for p in parameters),
                    objective_kind=self.method,
                    student_posterior_is_approximate=True,
                    query_targets_in_optimizer=False,
                    fixed_ignores_selection=fixed is not None,
                    irls_iterations=5 if not self.direct else 0)

    def predict(self, x):
        if self.coefs[0] is None:
            raise RuntimeError('Model must be fitted before prediction')
        with torch.no_grad():
            z = [net.standard(np.asarray(x, float)) for net in self.nets]
            output = self._decode_tensor(z, self.coefs).numpy()
        if not np.isfinite(output).all() or (output <= 0).any():
            raise FloatingPointError('Invalid positive decoded prediction')
        return output


def create(cfg):
    return GaussianControl(cfg) if cfg.get('method', 'student_joint') == 'gaussian_control' else RobustKernel(cfg)

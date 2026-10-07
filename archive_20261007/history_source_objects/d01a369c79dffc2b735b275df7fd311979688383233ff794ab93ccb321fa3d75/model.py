"""From-scratch functional CP/TT regression; no data/model/network I/O.

Input has 22 official scalar fields and two caller-audited T2 predictions.
Direct origins NEVER read those final two fields. The residual/control origins
require lawful row-excluded FIT predictions and FIT-only query predictions.
"""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import copy
import math
import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)
DTYPE = torch.float64


def metric(y, prediction):
    y, p = np.asarray(y, float), np.asarray(prediction, float)
    w = np.abs(y-p).sum(0) / np.abs(y).sum(0)
    return dict(wmape_iron=float(w[0]), wmape_time=float(w[1]),
                score=float(100.-50.*w.sum()))


def validate_input(x, require_baseline):
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[1] != 24 or not np.isfinite(x[:, :22]).all():
        raise ValueError('Input must have 22 finite official fields and two baseline slots')
    if require_baseline and (not np.isfinite(x[:, -2:]).all() or np.any(x[:, -2:] <= 0)):
        raise ValueError('Residual/control requires finite positive audited T2 predictions')
    return x


class ScalarBasis(nn.Module):
    """Six bounded smooth functions per field, initialized ONLY from FIT."""
    def __init__(self, fit_z):
        super().__init__()
        self.register_buffer('initial_centers', torch.quantile(
            fit_z, torch.tensor([.2, .5, .8], dtype=DTYPE), dim=0).T.clamp(-3., 3.))
        self.center_shift = nn.Parameter(torch.zeros((22, 3), dtype=DTYPE))
        self.log_width = nn.Parameter(torch.zeros((22, 3), dtype=DTYPE))

    def forward(self, z):
        centered = z[:, :, None] - (self.initial_centers + .75*self.center_shift.tanh())[None]
        widths = self.log_width.clamp(-.6, .6).exp()[None]
        rbf = torch.exp(-.5*(centered/widths).square())
        smooth = z.tanh()
        return torch.cat((torch.ones_like(z)[:, :, None], smooth[:, :, None],
                          smooth.square()[:, :, None], rbf), dim=-1)


class TensorFunction(nn.Module):
    """CP is a sum of separable products; TT is matrix-valued core contraction.

    There is no expanded 6**22 tensor. Every core sees exactly ONE scalar field.
    Shared rank channels are linearly decoded into the two output coordinates.
    """
    def __init__(self, fit_z, kind, rank=3, zero_output=False):
        super().__init__()
        if kind not in ('cp', 'tt') or not 1 <= rank <= 4:
            raise ValueError('Declared kinds are cp/tt and rank must be 1..4')
        self.kind, self.rank = kind, int(rank)
        self.basis = ScalarBasis(fit_z)
        self.skip = nn.Parameter(torch.zeros((22, 5, 2), dtype=DTYPE))
        self.bias = nn.Parameter(torch.zeros(2, dtype=DTYPE))
        self.readout = nn.Parameter(torch.randn((rank, 2), dtype=DTYPE)*.03)
        if zero_output:
            with torch.no_grad():
                self.readout.zero_()
        if kind == 'cp':
            self.cp_coefficients = nn.Parameter(torch.randn((22, rank, 5), dtype=DTYPE)*.15)
            self.cores = nn.ParameterList()
        else:
            self.cores = nn.ParameterList([
                nn.Parameter(torch.randn((1 if i == 0 else rank, rank, 6), dtype=DTYPE)*.15)
                for i in range(22)])
            self.register_buffer('identity', torch.eye(rank, dtype=DTYPE))

    def _contract(self, basis):
        if self.kind == 'cp':
            # g_jr=exp(.12*tanh(a_jr dot phi_j)); use log-products for stability.
            # Each factor is strictly in exp([-.12,.12]); the 22-factor product
            # is bounded by exp(2.64), even before the output bounding below.
            logits = torch.einsum('ndb,drb->ndr', basis[:, :, 1:], self.cp_coefficients)
            return (.12*logits.tanh().sum(1)).exp()
        state = None
        for field, coefficients in enumerate(self.cores):
            delta = .10*torch.einsum('nb,lrb->nlr', basis[:, field], coefficients).tanh()/math.sqrt(self.rank)
            if field == 0:
                core = delta + torch.ones((1, self.rank), dtype=DTYPE)/math.sqrt(self.rank)
                state = core[:, 0, :]
            else:
                core = delta + self.identity[None]
                state = torch.bmm(state[:, None, :], core)[:, 0, :]
        return state

    def components(self, z):
        basis = self.basis(z)
        reference = self.basis(torch.zeros((1, 22), dtype=DTYPE))
        latent = self._contract(basis)
        ref_latent = self._contract(reference)
        interaction = (latent-ref_latent) @ self.readout
        additive = torch.einsum('ndb,dbt->nt', basis[:, :, 1:]-reference[:, :, 1:], self.skip)
        return additive, interaction, latent

    def forward(self, z):
        additive, interaction, _ = self.components(z)
        return self.bias + additive + interaction

    def regularizer(self):
        # This is a fixed head-channel/group penalty, NOT automatic rank search.
        squared = torch.stack([p.square().mean() for p in self.parameters()]).mean()
        head_groups = torch.sqrt(self.readout.square().sum(1)+1e-10).mean()
        return 2e-5*squared + 1e-5*head_groups


class FunctionalTensorRegressor:
    def __init__(self, cfg):
        self.cfg = dict(cfg)
        self.method = cfg.get('method', 'tt_direct')
        if self.method not in ('t2_control', 'cp_direct', 'tt_direct', 'cp_residual', 'tt_residual'):
            raise ValueError('Unknown functional tensor graph')
        self.requires_baseline = self.method in ('t2_control', 'cp_residual', 'tt_residual')
        self.active = False

    def _standard(self, x):
        # Exactly 22 fields: even residual TT does not feed the T2 means into
        # its representation; it uses them only as the lawful output offset.
        raw = np.asarray(x[:, :22], float)
        return torch.tensor(np.clip((raw-self.center)/self.scale, -8., 8.), dtype=DTYPE)

    def _predict_tensor(self, z, baseline=None):
        output = self.net(z)
        if self.method in ('cp_residual', 'tt_residual'):
            correction = .4*torch.tanh(output/.4)
            return baseline*correction.exp()
        correction = 4.*torch.tanh(output/4.)
        return self.unit_tensor*correction.exp()

    def fit(self, x, y, selection=None, fixed=None, seed=0):
        # This branch occurs BEFORE validating/unpacking selection: malformed
        # selection objects are physically discarded during frozen refits.
        active_selection = None if fixed is not None else selection
        x = validate_input(x, self.requires_baseline)
        y = np.asarray(y, float)
        if y.shape != (len(x), 2) or len(x) < 3 or not np.isfinite(y).all() or np.any(y <= 0):
            raise ValueError('FIT y must be finite positive n-by-2, n>=3')
        steps = int(fixed if fixed is not None else self.cfg.get('max_steps', 180))
        if not 0 <= steps <= 200:
            raise ValueError('Training steps must be in 0..200')
        provenance = dict(caller_baseline_audit_required=self.requires_baseline,
                          baseline_provenance_checked_by_model=False,
                          supplied_baseline_requires_row_excluded_FIT=self.requires_baseline,
                          query_baseline_must_use_FIT_only_teacher=self.requires_baseline,
                          no_teacher_or_data_files_read=True, external_weights_used=False,
                          direct_origin_reads_baseline_slots=False,
                          selection_labels_in_optimizer=False,
                          fixed_ignores_selection=fixed is not None,
                          official_score_used=False, max_allowed_steps=200)
        if self.method == 't2_control':
            row = dict(step=0, training=metric(y, x[:, -2:]), parent_control=True)
            if active_selection is not None:
                sx, sy = active_selection[:2]
                row['selection'] = metric(sy, validate_input(sx, True)[:, -2:])
                row['train_selection_score_gap'] = row['training']['score']-row['selection']['score']
            return dict(steps=0, curves=[row], parameters=0, method=self.method, **provenance)
        self.units = y.mean(0)
        self.unit_tensor = torch.tensor(self.units, dtype=DTYPE)
        raw = np.asarray(x[:, :22], float)
        self.center = raw.mean(0)
        self.scale = np.maximum(raw.std(0), 1e-8)
        z = self._standard(x)
        torch.manual_seed(int(seed)+7117)
        rank = int(self.cfg.get('rank', 3))
        self.net = TensorFunction(z, 'cp' if self.method in ('cp_direct', 'cp_residual') else 'tt',
                                  rank, zero_output=self.method in ('cp_residual', 'tt_residual'))
        target = torch.tensor(y, dtype=DTYPE)
        fit_base = torch.tensor(np.asarray(x[:, -2:], float), dtype=DTYPE) if self.requires_baseline else None
        optimizer = torch.optim.Adam(self.net.parameters(), lr=.02)
        if active_selection is not None:
            sx, sy = active_selection[:2]
            sx = validate_input(sx, self.requires_baseline)
            sy = np.asarray(sy, float)
            if sy.shape != (len(sx), 2) or not np.isfinite(sy).all() or np.any(sy <= 0):
                raise ValueError('Selection labels must be finite positive n-by-2')
            selection_z = self._standard(sx)
            selection_base = torch.tensor(np.asarray(sx[:, -2:], float), dtype=DTYPE) if self.requires_baseline else None
        else:
            sx = sy = selection_z = selection_base = None
        curves, chosen, best_state, best_score = [], steps, None, -float('inf')

        def checkpoint(step):
            with torch.no_grad():
                fit_prediction = self._predict_tensor(z, fit_base)
                additive, interaction, latent = self.net.components(z)
                normalized_error = (fit_prediction-target)/self.unit_tensor
                # Smooth original-unit absolute error, normalized only by FIT
                # target means; no log-MSE evidence or query-derived weighting.
                objective = torch.sqrt(normalized_error.square()+1e-8).mean()+self.net.regularizer()
                row = dict(step=step, training=metric(y, fit_prediction.numpy()),
                           fit_objective=float(objective), fit_normalized_absolute_error=float(normalized_error.abs().mean()),
                           fit_log_error_mean=(fit_prediction.log()-target.log()).mean(0).tolist(),
                           additive_rms=float(additive.square().mean().sqrt()),
                           tensor_interaction_rms=float(interaction.square().mean().sqrt()),
                           contracted_state_rms=float(latent.square().mean().sqrt()),
                           readout_group_norms=self.net.readout.square().sum(1).sqrt().tolist(),
                           graph=self.method, shared_tensor_two_heads=True)
                if active_selection is not None:
                    predicted = self._predict_tensor(selection_z, selection_base).numpy()
                    row['selection'] = metric(sy, predicted)
                    row['train_selection_score_gap'] = row['training']['score']-row['selection']['score']
                    nonlocal chosen, best_state, best_score
                    if row['selection']['score'] > best_score:
                        best_score, chosen = row['selection']['score'], step
                        best_state = copy.deepcopy(self.net.state_dict())
                curves.append(row)

        checkpoint(0)
        for step in range(1, steps+1):
            optimizer.zero_grad()
            prediction = self._predict_tensor(z, fit_base)
            error = (prediction-target)/self.unit_tensor
            loss = torch.sqrt(error.square()+1e-8).mean()+self.net.regularizer()
            if not torch.isfinite(loss):
                raise FloatingPointError('Functional tensor objective is nonfinite')
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 3.)
            optimizer.step()
            if step % 10 == 0 or step == steps:
                checkpoint(step)
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.active = chosen > 0
        return dict(steps=chosen, curves=curves, parameters=sum(p.numel() for p in self.net.parameters()),
                    method=self.method, rank=rank, scalar_fields=22, scalar_basis_size=6,
                    target='original_units_smoothed_WMAPE', dtype='float64', threads=1,
                    tensor_rank_is_fixed=True, no_parameter_or_seed_grid=True, **provenance)

    def predict(self, x):
        x = validate_input(x, self.requires_baseline)
        if self.method == 't2_control' or (self.method in ('cp_residual', 'tt_residual') and not self.active):
            return x[:, -2:].copy()
        with torch.no_grad():
            baseline = torch.tensor(np.asarray(x[:, -2:], float), dtype=DTYPE) if self.requires_baseline else None
            prediction = self._predict_tensor(self._standard(x), baseline).numpy()
        if not np.isfinite(prediction).all() or np.any(prediction <= 0):
            raise FloatingPointError('Positive functional tensor decode failed')
        return prediction


def create(cfg):
    return FunctionalTensorRegressor(cfg)


def recommended_configs():
    common = dict(rank=3, max_steps=180)
    return [dict(common, id='T_actual_T2', method='t2_control'),
            dict(common, id='T_CP_direct', method='cp_direct'),
            dict(common, id='T_TT_direct', method='tt_direct'),
            dict(common, id='T_CP_residual', method='cp_residual'),
            dict(common, id='T_TT_residual', method='tt_residual')]


# V8 implementation follows the unmodified V7 definitions above. The legacy
# control executes that same class, with only its routing method normalized.
def irls_profile(features, target, ridge=1e-3, epsilon=1e-3, iterations=3):
    """Differentiable finite IRLS for normalized-original-unit Charbonnier + ridge.

    Each output has its own FIT residual weights; shared features couple the
    learned representation. This is a declared approximate profile, not an
    exact L1 minimizer, Gaussian evidence or an assertion of convergence.
    """
    n, width = features.shape
    identity = torch.eye(width, dtype=DTYPE)
    weights = torch.ones_like(target)
    theta = None
    last_normal = last_rhs = None
    for _ in range(int(iterations)+1):
        normal = torch.einsum('ni,nt,nj->tij', features, weights, features)/n + ridge*identity[None]
        rhs = torch.einsum('ni,nt,nt->ti', features, weights, target)/n
        theta = torch.linalg.solve(normal, rhs[:, :, None])[:, :, 0].T
        residual = features @ theta-target
        weights = torch.rsqrt(residual.square()+epsilon**2)
        last_normal, last_rhs = normal, rhs
    final_gradient = features.T @ (residual*weights)/n + ridge*theta
    solved_equation = torch.bmm(last_normal, theta.T[:, :, None])[:, :, 0]-last_rhs
    return theta, dict(final_stationarity=final_gradient.square().sum().sqrt(),
                       last_solve_residual=solved_equation.square().sum().sqrt())


class OrthogonalTensorRegressor:
    def __init__(self, cfg):
        self.cfg = dict(cfg)
        self.method = cfg.get('method', 'orth_tt_direct')
        if self.method not in ('orth_tt_direct', 'orth_tt_residual', 'orth_additive_direct', 'orth_additive_residual'):
            raise ValueError('Only the declared orthogonal-TT graphs are supported')
        self.requires_baseline = self.method in ('orth_tt_residual', 'orth_additive_residual')
        self.is_additive = self.method in ('orth_additive_direct', 'orth_additive_residual')
        self.active = False

    def _standard(self, x):
        return torch.tensor(np.clip((np.asarray(x[:, :22], float)-self.center)/self.scale, -8., 8.), dtype=DTYPE)

    def _additive(self, z):
        basis = self.additive_basis(z)[:, :, 1:].flatten(1)
        normalized = (basis-self.additive_center)/self.additive_scale
        return torch.cat((torch.ones((len(z), 1), dtype=DTYPE), normalized), dim=1)

    def _tensor_state(self, z):
        if self.is_additive:
            raise RuntimeError('Additive-only graph must never read a TT state')
        return self.net._contract(self.net.basis(z))

    def _profile_features(self, z, additive, additive_inverse):
        if self.is_additive:
            # This graph has no TensorFunction and no core parameters. It
            # profiles exactly the same FIT additive basis and head objective.
            empty = torch.empty((len(z), 0), dtype=DTYPE)
            projection = torch.empty((additive.shape[1], 0), dtype=DTYPE)
            return additive, projection, torch.empty(0, dtype=DTYPE), torch.tensor(0., dtype=DTYPE), empty
        raw_state = self._tensor_state(z)
        projection = additive_inverse @ raw_state
        residual_state = raw_state-additive @ projection
        # Use only FIT state scales. A relative floor prevents amplification of
        # machine-precision residuals after an almost additive contraction.
        floor = (.01*raw_state.std(0, unbiased=False)).clamp_min(1e-6)
        scale = torch.maximum(residual_state.std(0, unbiased=False), floor)
        normalized = residual_state/scale
        features = torch.cat((additive, normalized), dim=1)
        leakage = (additive.T @ residual_state/len(z)).abs().max()
        return features, projection, scale, leakage, residual_state

    def _query_features(self, x):
        z = self._standard(x)
        additive = self._additive(z)
        if self.is_additive:
            return additive
        residual_state = self._tensor_state(z)-additive @ self.projection
        # No FIT statistics, projection or profile coefficients are recomputed
        # using query features. The cached checkpoint is the complete function.
        return torch.cat((additive, residual_state/self.interaction_scale), dim=1)

    def _baseline_tensor(self, x):
        if self.requires_baseline:
            return torch.tensor(np.asarray(x[:, -2:], float), dtype=DTYPE)
        return self.unit_tensor[None].expand(len(x), -1)

    def _decode(self, features, base, head=None):
        head = self.head if head is None else head
        linear = base + self.unit_tensor*(features @ head)
        floor = self.unit_tensor*1e-5
        return torch.maximum(linear, floor), linear

    def fit(self, x, y, selection=None, fixed=None, seed=0):
        active_selection = None if fixed is not None else selection
        x = validate_input(x, self.requires_baseline)
        y = np.asarray(y, float)
        if y.shape != (len(x), 2) or len(x) < 3 or not np.isfinite(y).all() or np.any(y <= 0):
            raise ValueError('FIT y must be finite positive n-by-2')
        steps = int(fixed if fixed is not None else self.cfg.get('max_steps', 1 if self.is_additive else 180))
        if not 0 <= steps <= 200:
            raise ValueError('Profiled tensor budget must be in 0..200')
        rank = 0 if self.is_additive else int(self.cfg.get('rank', 3))
        if not self.is_additive and not 1 <= rank <= 4:
            raise ValueError('Fixed tensor rank must be 1..4')
        if self.is_additive and steps not in (0, 1):
            raise ValueError('Additive-only head is one atomic FIT profile; fixed steps must be 0 or 1')
        self.active = False
        raw = np.asarray(x[:, :22], float)
        self.center, self.scale = raw.mean(0), np.maximum(raw.std(0), 1e-8)
        self.units = y.mean(0)
        self.unit_tensor = torch.tensor(self.units, dtype=DTYPE)
        target = torch.tensor(y, dtype=DTYPE)
        z = self._standard(x)
        torch.manual_seed(int(seed)+7117)
        if self.is_additive:
            self.net = None
            self.additive_basis = ScalarBasis(z)
        else:
            self.net = TensorFunction(z, 'tt', rank)
            # Only the tensor cores and their scalar functions are optimized.
            # Old skip/readout/bias attributes are retained solely for layout,
            # and cannot recreate an Adam-trained additive shortcut.
            for name, parameter in self.net.named_parameters():
                if name in ('skip', 'readout', 'bias'):
                    parameter.requires_grad_(False)
            self.additive_basis = copy.deepcopy(self.net.basis)
        for p in self.additive_basis.parameters():
            p.requires_grad_(False)
        with torch.no_grad():
            raw_additive = self.additive_basis(z)[:, :, 1:].flatten(1)
            self.additive_center = raw_additive.mean(0)
            self.additive_scale = raw_additive.std(0, unbiased=False).clamp_min(1e-5)
            additive = self._additive(z)
            additive_inverse = torch.linalg.pinv(additive, rtol=1e-10)
            additive_rank = int(torch.linalg.matrix_rank(additive, rtol=1e-10))
        base = self._baseline_tensor(x)
        normalized_target = (target-base)/self.unit_tensor
        self.projection = torch.zeros((additive.shape[1], rank), dtype=DTYPE)
        self.interaction_scale = torch.ones(rank, dtype=DTYPE)
        self.head = torch.zeros((additive.shape[1]+rank, 2), dtype=DTYPE)
        params = [] if self.is_additive else [p for p in self.net.parameters() if p.requires_grad]
        optimizer = None if self.is_additive else torch.optim.Adam(params, lr=.01)
        if active_selection is not None:
            sx, sy = active_selection[:2]
            sx = validate_input(sx, self.requires_baseline)
            sy = np.asarray(sy, float)
            if sy.shape != (len(sx), 2) or not np.isfinite(sy).all() or np.any(sy <= 0):
                raise ValueError('Selection y must be finite positive n-by-2')
        else:
            sx = sy = None
        chosen, best, best_score, curves = steps, None, -float('inf'), []

        def profile():
            features, projection, scale, leakage, residual_state = self._profile_features(z, additive, additive_inverse)
            theta, diagnostics = irls_profile(features, normalized_target)
            prediction, linear = self._decode(features, base, theta)
            error = (prediction-target)/self.unit_tensor
            core_penalty = torch.tensor(0., dtype=DTYPE) if self.is_additive else 1e-5*torch.stack([p.square().mean() for p in params]).mean()
            objective = torch.sqrt(error.square()+1e-6).mean() + .00025*theta.square().sum() + core_penalty
            return objective, features, theta, projection, scale, leakage, residual_state, diagnostics, prediction, linear

        def checkpoint(step):
            nonlocal chosen, best, best_score
            with torch.no_grad():
                if step:
                    result = profile()
                    objective, features, theta, projection, scale, leakage, residual_state, diagnostics, predicted, linear = result
                    self.projection, self.interaction_scale, self.head = projection.clone(), scale.clone(), theta.clone()
                    self.active = True
                    row = dict(step=step, training=metric(y, predicted.numpy()),
                               fit_objective=float(objective), projection_additive_leakage=float(leakage),
                               interaction_fit_scale=scale.tolist(),
                               orthogonal_interaction_RMS=0. if self.is_additive else float(residual_state.square().mean().sqrt()),
                               normalized_interaction_RMS=0. if self.is_additive else float(features[:, -rank:].square().mean().sqrt()),
                               additive_head_RMS=float((features @ theta).square().mean().sqrt()) if self.is_additive else float((features[:, :-rank] @ theta[:-rank]).square().mean().sqrt()),
                               tensor_head_RMS=0. if self.is_additive else float((features[:, -rank:] @ theta[-rank:]).square().mean().sqrt()),
                               head_l2=theta.square().sum(0).sqrt().tolist(),
                               head_last_normal_equation_residual=float(diagnostics['last_solve_residual']),
                               head_final_Charbonnier_stationarity=float(diagnostics['final_stationarity']),
                               FIT_positive_floor_fraction=float((linear < self.unit_tensor*1e-5).double().mean()))
                else:
                    row = dict(step=0, training=metric(y, base.numpy()), parent_control=self.requires_baseline,
                               projection_additive_leakage=0., tensor_head_RMS=0., additive_head_RMS=0.)
                if active_selection is not None:
                    sp = self.predict(sx)
                    row['selection'] = metric(sy, sp)
                    row['train_selection_score_gap'] = row['training']['score']-row['selection']['score']
                    if row['selection']['score'] > best_score:
                        best_score, chosen = row['selection']['score'], step
                        best = (None if self.is_additive else copy.deepcopy(self.net.state_dict()), self.projection.clone(),
                                self.interaction_scale.clone(), self.head.clone(), self.active)
                curves.append(row)

        checkpoint(0)
        if self.is_additive:
            if steps:
                checkpoint(1)
        else:
            for step in range(1, steps+1):
                optimizer.zero_grad()
                objective = profile()[0]
                if not torch.isfinite(objective):
                    raise FloatingPointError('Orthogonal tensor objective nonfinite')
                objective.backward()
                nn.utils.clip_grad_norm_(params, 3.)
                optimizer.step()
                if step % 10 == 0 or step == steps:
                    checkpoint(step)
        if best is not None:
            network, self.projection, self.interaction_scale, self.head, self.active = best
            if not self.is_additive:
                self.net.load_state_dict(network)
        return dict(steps=chosen, curves=curves,
                    parameters=(0 if self.is_additive else sum(p.numel() for p in self.net.parameters()))+self.head.numel(),
                    trainable_core_parameters=sum(p.numel() for p in params),
                    method=self.method, rank=rank, max_allowed_steps=200, dtype='float64', threads=1,
                    scalar_fields=22, additive_basis_size=additive.shape[1], FIT_additive_rank=additive_rank,
                    head_ridge=.001, head_Charbonnier_epsilon=.001, head_IRLS_reweightings=3,
                    profile_is_exact_L1_minimum=False, profile_gradient_through_linear_solves=True,
                    positive_decode_floor_is_fixed=True, query_positivity_floor_fraction=self._last_floor_fraction if hasattr(self,'_last_floor_fraction') else None,
                    direct_origin_reads_baseline_slots=self.requires_baseline, caller_baseline_audit_required=self.requires_baseline,
                    baseline_provenance_checked_by_model=False,
                    supplied_baseline_requires_row_excluded_FIT=self.requires_baseline,
                    query_baseline_must_use_FIT_only_teacher=self.requires_baseline,
                    fixed_ignores_selection=fixed is not None, selection_labels_in_optimizer=False,
                    official_score_used=False, no_teacher_or_data_files_read=True, external_weights_used=False,
                    additive_only=self.is_additive, no_TT_state_or_core_used=self.is_additive)

    def predict(self, x):
        x = validate_input(x, self.requires_baseline)
        if not self.active:
            if self.requires_baseline:
                return x[:, -2:].copy()
            return np.broadcast_to(self.units, (len(x), 2)).copy()
        with torch.no_grad():
            predicted, linear = self._decode(self._query_features(x), self._baseline_tensor(x))
            self._last_floor_fraction = float((linear < self.unit_tensor*1e-5).double().mean())
            p = predicted.numpy()
        if not np.isfinite(p).all() or np.any(p <= 0):
            raise FloatingPointError('Positive profiled tensor decode failed')
        return p


def create(cfg):
    if cfg.get('method') == 'tt_direct_control':
        legacy = dict(cfg, method='tt_direct')
        return FunctionalTensorRegressor(legacy)
    return OrthogonalTensorRegressor(cfg)


def recommended_configs():
    common = dict(rank=3, max_steps=180)
    return [dict(common, id='O_TT_original_direct', method='tt_direct_control'),
            dict(common, id='O_TT_orthogonal_direct', method='orth_tt_direct'),
            dict(common, id='O_TT_orthogonal_residual', method='orth_tt_residual'),
            dict(id='O_Additive_profile_direct', method='orth_additive_direct', rank=0, max_steps=1),
            dict(id='O_Additive_profile_residual', method='orth_additive_residual', rank=0, max_steps=1)]

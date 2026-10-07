"""Official-FIT-only conditional scalar spline densities; no external weights.

Equations: Durkan et al., Neural Spline Flows, Appendix A.1-A.3.
This finite conditional density experiment is not a full author implementation.
"""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import copy
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(1)
DTYPE = torch.float64
BINS, BOUND, MIN_BIN, MIN_DERIV, MIN_SCALE = 8, 3., .001, .001, .001
DERIV_IDENTITY = math.log(math.expm1(1-MIN_DERIV))


def spline_parameters(raw):
    if raw.shape[-1] != 3*BINS-1:
        raise ValueError('Invalid spline parameter count')
    widths = MIN_BIN+(1-BINS*MIN_BIN)*raw[..., :BINS].softmax(-1)
    heights = MIN_BIN+(1-BINS*MIN_BIN)*raw[..., BINS:2*BINS].softmax(-1)
    widths, heights = widths*(2*BOUND), heights*(2*BOUND)
    x = torch.cat((torch.full_like(widths[..., :1], -BOUND), -BOUND+widths.cumsum(-1)), -1)
    y = torch.cat((torch.full_like(heights[..., :1], -BOUND), -BOUND+heights.cumsum(-1)), -1)
    # Endpoint values are constants: derivatives of the identity tails are one.
    x = torch.cat((x[..., :-1], torch.full_like(x[..., -1:], BOUND)), -1)
    y = torch.cat((y[..., :-1], torch.full_like(y[..., -1:], BOUND)), -1)
    internal = MIN_DERIV+F.softplus(raw[..., 2*BINS:])
    derivatives = torch.cat((torch.ones_like(internal[..., :1]), internal, torch.ones_like(internal[..., :1])), -1)
    return widths, heights, x, y, derivatives


def identity_shape(shape):
    raw = torch.zeros(*shape, 3*BINS-1, dtype=DTYPE)
    raw[..., 2*BINS:] = DERIV_IDENTITY
    return raw


def rqs(value, raw, inverse=False):
    """Monotone RQS with identity tails, scalar values and broadcast parameters."""
    raw = torch.broadcast_to(raw, (*value.shape, 3*BINS-1))
    widths, heights, x, y, d = spline_parameters(raw)
    inside = (value >= -BOUND) & (value <= BOUND)
    output, logjac = value.clone(), torch.zeros_like(value)
    if not inside.any():
        return output, logjac
    v = value[inside]
    w, h, xk, yk, dk = [p[inside] for p in (widths, heights, x, y, d)]
    knots = yk if inverse else xk
    index = ((v[:, None] >= knots).sum(-1)-1).clamp(0, BINS-1)
    def pick(a, offset=0):
        return a.gather(-1, (index+offset)[:, None])[:, 0]
    wb, hb, xb, yb, left, right = pick(w), pick(h), pick(xk), pick(yk), pick(dk), pick(dk, 1)
    slope = hb/wb
    curvature = left+right-2*slope
    if inverse:
        dy = v-yb
        a = dy*curvature+hb*(slope-left)
        b = hb*left-dy*curvature
        c = -slope*dy
        discriminant = b.square()-4*a*c
        tolerance = 1e-12*(b.square()+(4*a*c).abs()+1)
        if (discriminant < -tolerance).any():
            raise FloatingPointError('Negative spline inverse discriminant')
        root = discriminant.clamp_min(0).sqrt()
        # Stable quadratic root, including the identity limit a=0.
        xi = (2*c)/(-b-root)
        if not torch.isfinite(xi).all() or (xi < -1e-9).any() or (xi > 1+1e-9).any():
            raise FloatingPointError('Invalid inverse spline root')
        result = xb+xi*wb
    else:
        xi = (v-xb)/wb
        denominator = slope+curvature*xi*(1-xi)
        result = yb+hb*(slope*xi.square()+left*xi*(1-xi))/denominator
    denominator = slope+curvature*xi*(1-xi)
    numerator = slope.square()*(right*xi.square()+2*slope*xi*(1-xi)+left*(1-xi).square())
    forward_logjac = numerator.log()-2*denominator.log()
    output[inside] = result
    logjac[inside] = -forward_logjac if inverse else forward_logjac
    if not torch.isfinite(output).all() or not torch.isfinite(logjac).all():
        raise FloatingPointError('Nonfinite spline output')
    return output, logjac


def metric(y, prediction):
    y, p = np.asarray(y, float), np.asarray(prediction, float)
    errors = np.abs(y-p).sum(0)/np.abs(y).sum(0)
    return dict(wmape_iron=float(errors[0]), wmape_time=float(errors[1]), score=float(100-50*errors.sum()))


def validate(x, residual):
    x = np.asarray(x, float)
    if x.ndim != 2 or x.shape[1] != 24 or not np.isfinite(x[:, :22]).all():
        raise ValueError('Expected finite raw22 and two audited parent slots')
    if residual and (not np.isfinite(x[:, 22:]).all() or (x[:, 22:] <= 0).any()):
        raise ValueError('Residual needs positive caller-audited parent pair')
    return x


class FitStandardizer:
    def __init__(self, fit):
        self.mean = np.asarray(fit, float).mean(0)
        self.scale = np.asarray(fit, float).std(0)
        self.scale[self.scale < 1e-12] = 1

    def transform(self, x):
        return torch.tensor((np.asarray(x, float)-self.mean)/self.scale, dtype=DTYPE)


class DensityNetwork(nn.Module):
    def __init__(self, dimensions, shape_mode, initial_scale, location):
        super().__init__()
        self.dimensions, self.shape_mode = dimensions, shape_mode
        self.conditioner = nn.Sequential(nn.Linear(22, 32, dtype=DTYPE), nn.Tanh(),
                                         nn.Linear(32, 32, dtype=DTYPE), nn.Tanh())
        outputs = 2*dimensions+(dimensions*(3*BINS-1) if shape_mode == 'conditional' else 0)
        self.head = nn.Linear(32, outputs, dtype=DTYPE)
        with torch.no_grad():
            self.head.weight.zero_(); self.head.bias.zero_()
            self.head.bias[:dimensions] = torch.tensor(location, dtype=DTYPE)
            self.head.bias[dimensions:2*dimensions] = torch.tensor(np.log(np.expm1(initial_scale-MIN_SCALE)), dtype=DTYPE)
            if shape_mode == 'conditional':
                self.head.bias[2*dimensions:] = identity_shape((dimensions,)).flatten()
        if shape_mode == 'shared':
            self.shared_shape = nn.Parameter(identity_shape((dimensions,)))

    def coordinates(self, features):
        output = self.head(self.conditioner(features))
        n, d = len(features), self.dimensions
        mu, scale = output[:, :d], MIN_SCALE+F.softplus(output[:, d:2*d])
        if self.shape_mode == 'shared':
            raw = self.shared_shape.expand(n, d, 3*BINS-1)
        elif self.shape_mode == 'conditional':
            raw = output[:, 2*d:].reshape(n, d, 3*BINS-1)
        else:
            raw = None
        return mu, scale, raw

    def latent_and_logjac(self, features, target):
        mu, scale, raw = self.coordinates(features)
        standardized = (target-mu)/scale
        z, invlogjac = rqs(standardized, raw, inverse=True) if raw is not None else (standardized, torch.zeros_like(standardized))
        return z, invlogjac-scale.log()

    def nll(self, features, target, log_target_jacobian):
        z, logjac = self.latent_and_logjac(features, target)
        return .5*z.square()+.5*math.log(2*math.pi)-logjac+log_target_jacobian

    def median(self, features):
        mu, scale, raw = self.coordinates(features)
        zero = torch.zeros_like(mu)
        transformed = rqs(zero, raw)[0] if raw is not None else zero
        return mu+scale*transformed


class DensityRegressor:
    def __init__(self, cfg):
        self.cfg = dict(cfg)
        self.residual = cfg['origin'] == 'residual'

    def _coordinate(self, y, baseline):
        y = torch.as_tensor(y, dtype=DTYPE)
        if self.residual:
            return (y[:, 1:2]/baseline[:, 1:2]).log(), y[:, 1:2].log()
        return y.log(), y.log()

    def _prediction(self, z, baseline):
        median = self.net.median(z)
        if self.residual:
            result = torch.stack((baseline[:, 0], baseline[:, 1]*median[:, 0].exp()), 1)
        else:
            result = median.exp()
        if not torch.isfinite(result).all() or (result <= 0).any():
            raise FloatingPointError('Invalid exponential median; no post-hoc clipping')
        return result

    def fit(self, x, y, selection=None, fixed=None, seed=20261002):
        x, y = validate(x, self.residual), np.asarray(y, float)
        if y.shape != (len(x), 2) or not np.isfinite(y).all() or (y <= 0).any():
            raise ValueError('FIT targets must be positive finite')
        steps = int(self.cfg.get('max_steps', 64) if fixed is None else fixed)
        if not 0 <= steps <= 64:
            raise ValueError('Finite epoch ceiling 64')
        active_selection = selection if fixed is None else None
        self.standardizer = FitStandardizer(x[:, :22])
        z = self.standardizer.transform(x[:, :22])
        base = torch.tensor(x[:, 22:], dtype=DTYPE) if self.residual else None
        coordinate, jacobian = self._coordinate(y, base)
        dimensions = coordinate.shape[1]
        scale = np.maximum(coordinate.numpy().std(0), .01)
        location = np.zeros(dimensions) if self.residual else np.median(coordinate.numpy(), axis=0)
        torch.manual_seed(int(seed)+16016)
        self.net = DensityNetwork(dimensions, self.cfg['shape'], scale, location)
        initial = copy.deepcopy(self.net.state_dict())
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=.003, weight_decay=.0001)
        rng = np.random.default_rng(int(seed)+16016)
        if active_selection is not None:
            sx, sy = active_selection
            sx, sy = validate(sx, self.residual), np.asarray(sy, float)
            if sy.shape != (len(sx), 2) or not np.isfinite(sy).all() or (sy <= 0).any():
                raise ValueError('Selection targets invalid')
            sz = self.standardizer.transform(sx[:, :22])
            sb = torch.tensor(sx[:, 22:], dtype=DTYPE) if self.residual else None
            sc, sj = self._coordinate(sy, sb)
        best, chosen, state, curves = -float('inf'), steps, None, []
        gradients = dict(conditioner=0., affine=0., shape=0., batches=0)

        def checkpoint(step):
            nonlocal best, chosen, state
            with torch.no_grad():
                prediction = self._prediction(z, base)
                mu, sigma, raw = self.net.coordinates(z)
                median = self.net.median(z)
                standardized = (coordinate-mu)/sigma
                diagnostics = dict(minimum_scale=float(sigma.min()), mean_scale=float(sigma.mean()),
                    scale_near_floor_fraction=float((sigma < 2*MIN_SCALE).double().mean()),
                    median_coordinate_RMS=float(median.square().mean().sqrt()),
                    mean_location=float(mu.mean()), tail_fraction=float((standardized.abs() > BOUND).double().mean()),
                    total_parameter_motion=float(sum((v-initial[k]).square().sum() for k, v in self.net.state_dict().items()).sqrt()))
                if raw is not None:
                    w, h, _, _, deriv = spline_parameters(raw)
                    diagnostics.update(minimum_width=float(w.min()), minimum_height=float(h.min()), minimum_derivative=float(deriv.min()),
                        shape_parameter_motion=float((raw-identity_shape((dimensions,))).square().mean().sqrt()),
                        shape_at_zero_RMS=float(rqs(torch.zeros_like(mu), raw)[0].square().mean().sqrt()),
                        width_near_floor_fraction=float((w < 2*MIN_BIN*2*BOUND).double().mean()),
                        height_near_floor_fraction=float((h < 2*MIN_BIN*2*BOUND).double().mean()))
                row = dict(step=step, training=metric(y, prediction.numpy()),
                    fit_NLL_original_unit=float(self.net.nll(z, coordinate, jacobian).mean()),
                    origin=self.cfg['origin'], shape=self.cfg['shape'], diagnostics=diagnostics,
                    last_epoch_gradient_norm_sums=dict(gradients), FIT_floor_fraction=0.,
                    original_Iron_exact=bool(torch.equal(prediction[:, 0], base[:, 0])) if self.residual else None,
                    preprocessing_FIT_only=True)
                if active_selection is not None:
                    sp = self._prediction(sz, sb).numpy()
                    row['selection'] = metric(sy, sp)
                    row['selection_NLL_original_unit'] = float(self.net.nll(sz, sc, sj).mean())
                    row['train_selection_score_gap'] = row['training']['score']-row['selection']['score']
                    if row['selection']['score'] > best:
                        best, chosen, state = row['selection']['score'], step, copy.deepcopy(self.net.state_dict())
                curves.append(row)

        checkpoint(0)
        for epoch in range(1, steps+1):
            gradients = dict(conditioner=0., affine=0., shape=0., batches=0)
            order = rng.permutation(len(x))
            for start in range(0, len(x), 256):
                idx = order[start:start+256]
                optimizer.zero_grad(set_to_none=True)
                loss = self.net.nll(z[idx], coordinate[idx], jacobian[idx]).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite FIT density loss')
                loss.backward()
                for name, p in self.net.named_parameters():
                    if p.grad is not None:
                        if not torch.isfinite(p.grad).all():
                            raise FloatingPointError('Nonfinite density gradient')
                        group = 'conditioner' if name.startswith('conditioner') else 'shape' if name == 'shared_shape' else 'affine'
                        gradients[group] += float(p.grad.norm())
                gradients['batches'] += 1
                nn.utils.clip_grad_norm_(self.net.parameters(), 3)
                optimizer.step()
            if epoch in (4, 8, 16, 32, 64) or epoch == steps:
                checkpoint(epoch)
        if state is not None:
            self.net.load_state_dict(state)
        self.chosen = chosen
        return dict(steps=chosen, curves=curves, parameters=sum(p.numel() for p in self.net.parameters()),
            selection_labels_in_optimizer=False, fixed_ignores_selection=fixed is not None,
            external_weights_used=False, direct_origin_reads_baseline_slots=False,
            supplied_baseline_requires_row_excluded_FIT=self.residual, query_baseline_must_use_FIT_only_teacher=self.residual,
            no_teacher_or_data_files_read=True, source='from-scratch conditional monotone density, deterministic median',
            density_loss_is_not_score=True, no_post_hoc_clipping=True, one_cpu_thread=True)

    def predict(self, x):
        x = validate(x, self.residual)
        if self.residual and self.chosen == 0:
            return x[:, 22:].copy()
        with torch.no_grad():
            base = torch.tensor(x[:, 22:], dtype=DTYPE) if self.residual else None
            return self._prediction(self.standardizer.transform(x[:, :22]), base).numpy()


def create(cfg):
    return DensityRegressor(cfg)


def recommended_configs():
    common = dict(method='conditional_density', max_steps=64, bins=8, tail_bound=3.)
    return [dict(common, id='F_gaussian_time', origin='residual', shape='gaussian'),
            dict(common, id='F_shared_spline_time', origin='residual', shape='shared'),
            dict(common, id='F_conditional_spline_time', origin='residual', shape='conditional'),
            dict(common, id='F_gaussian_direct', origin='direct', shape='gaussian'),
            dict(common, id='F_conditional_spline_direct', origin='direct', shape='conditional')]

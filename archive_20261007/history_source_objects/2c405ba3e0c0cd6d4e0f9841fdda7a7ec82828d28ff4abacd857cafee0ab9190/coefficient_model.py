"""Cold, FIT-only coefficient-factorized physical regression.

SENN-inspired derivative matching of pre-clipping log response. This is a
finite-point soft inductive bias, not a physical explanation or global bound.
There is no input-dependent intercept, learned concept, bypass, or teacher.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F

ARMS = ('P', 'C', 'J')
PARAMETERS = 25678


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_features(x):
    require(x.ndim == 2 and x.shape[1] == 22, 'Exactly22 official fields')
    require(bool(torch.isfinite(x).all()), 'Finite official features')
    require(bool(((x[:, 21] == 0) | (x[:, 21] == 1)).all()), 'Canonical0/1 category')


def validate_targets(y, rows):
    require(y.shape == (rows, 2), 'Two physical targets')
    require(bool(torch.isfinite(y).all() and (y > 0).all()), 'Finite positive FIT targets')


def derive_statistics(fit_x, fit_y):
    validate_features(fit_x); validate_targets(fit_y, len(fit_x))
    require(len(fit_x) >= 2, 'At least two FIT rows')
    z = fit_x[:, :21].double()
    mean = z.mean(0); variance = (z - mean).square().mean(0)
    constant = variance == 0
    scale = torch.where(constant, torch.ones_like(variance), variance.sqrt())
    units = fit_y.double().mean(0)
    log_base = torch.quantile((fit_y.double()/units).log(), .5, dim=0,
                              interpolation='lower')
    return dict(mean=mean, scale=scale, constant=constant,
                units=units, log_base=log_base)


class CoefficientModel(nn.Module):
    def __init__(self, fit_x=None, fit_y=None, *, statistics=None):
        super().__init__()
        require((statistics is None and fit_x is not None and fit_y is not None)
                or (statistics is not None and fit_x is None and fit_y is None),
                'Both FIT arguments OR saved statistics, never partial or both')
        stats = derive_statistics(fit_x, fit_y) if statistics is None else statistics
        require(set(stats) == {'mean', 'scale', 'constant', 'units', 'log_base'},
                'Saved statistics exact fields')
        for name in ('mean', 'scale', 'constant', 'units', 'log_base'):
            value = stats[name].detach().clone()
            expected = (21,) if name in ('mean', 'scale', 'constant') else (2,)
            require(tuple(value.shape) == expected, 'Statistic shape '+name)
            require(value.dtype == (torch.bool if name == 'constant' else torch.float64),
                    'Statistic dtype '+name)
            if name != 'constant': require(bool(torch.isfinite(value).all()), 'Finite statistic')
            if name in ('scale', 'units'): require(bool((value > 0).all()), 'Positive statistic')
            self.register_buffer(name, value)
        self.encoder = nn.Sequential(
            nn.Linear(23, 128), nn.LayerNorm(128), nn.ReLU(),
            nn.Linear(128, 128), nn.LayerNorm(128), nn.ReLU(),
            nn.Linear(128, 32), nn.LayerNorm(32))
        self.coefficient_head = nn.Linear(32, 42)
        nn.init.zeros_(self.coefficient_head.weight)
        nn.init.zeros_(self.coefficient_head.bias)
        self.category_intercepts = nn.Parameter(torch.zeros(2, 2))
        require(sum(p.numel() for p in self.parameters()) == PARAMETERS,
                'Exact fixed allocation25678')

    def chart(self, raw, *, input_grad=False):
        validate_features(raw)
        require(raw.device == self.mean.device, 'Raw/statistics same device')
        z = ((raw[:, :21].double()-self.mean)/self.scale).float()
        # The optimization variable is the declared float32 FIT chart itself.
        # No chart->raw roundtrip and no derivative of the discrete category.
        z = z.detach().requires_grad_(input_grad)
        return z, raw[:, 21].long().detach()

    def components(self, z, category):
        require(z.ndim == 2 and z.shape[1] == 21, 'Continuous chart21')
        require(category.shape == (len(z),) and category.dtype == torch.long,
                'Discrete category shape/dtype')
        one_hot = F.one_hot(category, 2).to(dtype=z.dtype)
        theta = self.coefficient_head(self.encoder(torch.cat((z, one_hot), 1)))
        theta = theta.reshape(-1, 2, 21)
        # These four coefficients are global per category, never functions of z.
        intercept = self.category_intercepts[:, category].T.double()
        g = (theta.double()*z.double()[:, None, :]).sum(2)+intercept
        log_ratio = self.log_base+g
        prediction = log_ratio.clamp(-6., 6.).exp()*self.units
        return prediction, g, theta, log_ratio

    def forward(self, raw):
        z, category = self.chart(raw)
        return self.components(z, category)[0]

    def statistic_state(self):
        return {n: getattr(self, n) for n in ('mean', 'scale', 'constant', 'units', 'log_base')}


def physical_loss(prediction, targets, units):
    validate_targets(targets, len(prediction))
    require(prediction.shape == targets.shape, 'Prediction/target shape')
    require(bool(torch.isfinite(prediction).all()), 'Finite prediction')
    return ((prediction.double()-targets.double()).abs()/units).mean()


def coefficient_penalties(z, theta, g, *, create_graph=True):
    """Exact rowwise derivative for row-separable functions, not batch statistics.

    Input autograd evaluates two target sums. It never writes parameter .grad.
    Subtraction keeps BOTH Jacobian and theta paths in the parameter graph.
    """
    require(z.requires_grad and theta.shape == (len(z), 2, 21)
            and g.shape == (len(z), 2), 'Coefficient derivative shapes')
    jac = torch.stack([
        torch.autograd.grad(g[:, t].sum(), z, create_graph=create_graph,
                            retain_graph=True)[0] for t in range(2)], 1)
    matching = (jac.double()-theta.double()).square().mean()
    zero_slope = jac.double().square().mean()
    require(bool(torch.isfinite(matching) and torch.isfinite(zero_slope)), 'Finite derivative risk')
    return matching, zero_slope, jac


def objective(arm, prediction, targets, units, matching, zero_slope):
    require(arm in ARMS, 'Fixed arm')
    mae = physical_loss(prediction, targets, units)
    return mae + (matching if arm == 'C' else zero_slope if arm == 'J' else 0), mae

"""FIT-only differentiable oblivious tables inspired by NODE, not full NODE.

No files, network, external models, or row identities are accessed here.
Direct dual origins only read official fields 0:22; residual Time origins use
the separately audited parent pair as an output offset, not a routing feature.
"""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import copy
import itertools
import numpy as np
import torch
from torch import nn
from scipy.special import ndtri

torch.set_num_threads(1)
DTYPE = torch.float64


class _Entmax15(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores):
        # alpha=1.5: p_i = max(x_i/2 - tau, 0)^2 and sum(p)=1.
        z = scores / 2
        z = z - z.amax(-1, keepdim=True)
        ordered = z.sort(-1, descending=True).values
        count = torch.arange(1, z.shape[-1]+1, dtype=z.dtype, device=z.device)
        mean = ordered.cumsum(-1) / count
        mean_square = ordered.square().cumsum(-1) / count
        spread = count * (mean_square - mean.square())
        delta = (1-spread)/count
        tau = mean - delta.clamp_min(0).sqrt()
        support = (tau <= ordered) & (delta >= 0)
        size = support.sum(-1, keepdim=True).clamp_min(1)
        threshold = tau.gather(-1, size-1)
        probability = (z-threshold).clamp_min(0).square()
        ctx.save_for_backward(probability)
        return probability

    @staticmethod
    def backward(ctx, upstream):
        (probability,) = ctx.saved_tensors
        root = probability.sqrt()
        weighted = root * upstream
        return weighted - root * weighted.sum(-1, keepdim=True)/root.sum(-1, keepdim=True)


def entmax15(scores):
    return _Entmax15.apply(scores)


def binary_entmax(value):
    return entmax15(torch.stack((value, torch.zeros_like(value)), -1))[..., 0]


def choice_mass(comparison):
    weights = torch.ones_like(comparison[..., :1])
    for depth in range(comparison.shape[-1]):
        bit = torch.stack((comparison[..., depth], 1-comparison[..., depth]), -1)
        weights = (weights.unsqueeze(-1)*bit.unsqueeze(-2)).flatten(-2)
    return weights


def metric(y, prediction):
    y, p = np.asarray(y, float), np.asarray(prediction, float)
    error = np.abs(y-p).sum(0)/np.abs(y).sum(0)
    return dict(wmape_iron=float(error[0]), wmape_time=float(error[1]),
                score=float(100-50*error.sum()))


def validate(x, residual):
    x = np.asarray(x, float)
    if x.ndim != 2 or x.shape[1] != 24 or not np.isfinite(x[:, :22]).all():
        raise ValueError('Expected 22 finite official fields plus two parent slots')
    if residual and (not np.isfinite(x[:, 22:]).all() or (x[:, 22:] <= 0).any()):
        raise ValueError('Residual requires caller-audited positive parent predictions')
    return x


class FitQuantiles:
    def __init__(self, fit_x):
        self.levels = np.linspace(.001, .999, 99)
        self.knots = np.quantile(np.asarray(fit_x, float), self.levels, axis=0)
        self.constant = self.knots[-1] == self.knots[0]

    def transform(self, x):
        x = np.asarray(x, float)
        values = np.empty_like(x, dtype=float)
        for field in range(x.shape[1]):
            if self.constant[field]:
                values[:, field] = 0
            else:
                p = np.interp(x[:, field], self.knots[:, field], self.levels)
                values[:, field] = ndtri(np.clip(p, .001, .999))
        return torch.tensor(values, dtype=DTYPE)


class DecisionLayer(nn.Module):
    def __init__(self, fit_z, tables=32, depth=3, outputs=2, learned=True, zero=False):
        super().__init__()
        fields = fit_z.shape[1]
        self.selector = nn.Parameter(torch.rand(tables, depth, fields, dtype=DTYPE), requires_grad=learned)
        with torch.no_grad():
            projected = torch.einsum('nf,mdf->nmd', fit_z, entmax15(self.selector))
            rows = torch.randint(len(fit_z), (tables, depth))
            ts = torch.arange(tables)[:, None].expand(tables, depth)
            ds = torch.arange(depth)[None, :].expand(tables, depth)
            thresholds = projected[rows, ts, ds]
            # Initialize all FIT comparisons inside the differentiable region.
            scales = (projected-thresholds).abs().amax(0).clamp_min(.2)
        self.threshold = nn.Parameter(thresholds, requires_grad=learned)
        self.log_scale = nn.Parameter(scales.log(), requires_grad=learned)
        responses = torch.randn(tables, 2**depth, outputs, dtype=DTYPE)*.05
        if zero:
            responses.zero_()
        self.response = nn.Parameter(responses)

    def comparisons(self, z):
        selected = torch.einsum('nf,mdf->nmd', z, entmax15(self.selector))
        scale = self.log_scale.exp().clamp_min(1e-5)
        return binary_entmax((selected-self.threshold)/scale)

    def forward(self, z):
        weights = choice_mass(self.comparisons(z))
        return torch.einsum('nml,mlo->nmo', weights, self.response)


class TableNetwork(nn.Module):
    def __init__(self, fit_z, outputs, learned=True, hierarchical=False, zero=False):
        super().__init__()
        first_count = 16 if hierarchical else 32
        self.layers = nn.ModuleList([DecisionLayer(fit_z, first_count, outputs=outputs, learned=learned, zero=zero)])
        self.hierarchical = hierarchical
        if hierarchical:
            with torch.no_grad():
                state = self.layers[0](fit_z).flatten(1)
            self.layers.append(DecisionLayer(torch.cat((fit_z, state), 1), 16,
                                            outputs=outputs, learned=learned, zero=zero))

    def inputs(self, z):
        first = self.layers[0](z)
        if self.hierarchical:
            return [(self.layers[0], z), (self.layers[1], torch.cat((z, first.flatten(1)), 1))]
        return [(self.layers[0], z)]

    def forward(self, z):
        values = [layer(state) for layer, state in self.inputs(z)]
        return torch.cat(values, 1).mean(1)


class ObliviousRegressor:
    def __init__(self, cfg):
        self.cfg = dict(cfg)
        self.residual = cfg['origin'] == 'residual'
        self.learned = cfg['routing'] == 'learned'
        self.hierarchical = cfg.get('hierarchical', False)

    def _prediction(self, z, baseline):
        output = self.net(z)
        if self.residual:
            time = (baseline[:, 1]+output[:, 0]*self.units[1]).clamp_min(1e-6)
            return torch.stack((baseline[:, 0], time), 1)
        return ((output+self.center)*self.unit_tensor).clamp_min(1e-6)

    def fit(self, x, y, selection=None, fixed=None, seed=20261002):
        x = validate(x, self.residual)
        y = np.asarray(y, float)
        if y.shape != (len(x), 2) or not np.isfinite(y).all() or (y <= 0).any():
            raise ValueError('FIT target invalid')
        steps = int(self.cfg.get('max_steps', 64) if fixed is None else fixed)
        if steps < 0 or steps > 64:
            raise ValueError('Fixed finite 64-epoch ceiling')
        active_selection = selection if fixed is None else None
        self.quantiles = FitQuantiles(x[:, :22])
        z = self.quantiles.transform(x[:, :22])
        self.units = y.mean(0)
        self.unit_tensor = torch.tensor(self.units, dtype=DTYPE)
        self.center = torch.tensor(np.median(y, axis=0)/self.units, dtype=DTYPE)
        torch.manual_seed(int(seed)+15015)
        self.net = TableNetwork(z, outputs=1 if self.residual else 2,
                                learned=self.learned, hierarchical=self.hierarchical, zero=self.residual)
        initial_routing = [{k: v.detach().clone() for k, v in layer.named_parameters() if k != 'response'}
                           for layer in self.net.layers]
        target = torch.tensor(y, dtype=DTYPE)
        base = torch.tensor(x[:, 22:], dtype=DTYPE) if self.residual else None
        optimizer = torch.optim.AdamW([p for p in self.net.parameters() if p.requires_grad], lr=.02, weight_decay=.0001)
        rng = np.random.default_rng(int(seed)+15015)
        if active_selection is not None:
            sx, sy = active_selection
            sx = validate(sx, self.residual)
            sy = np.asarray(sy, float)
            if sy.shape != (len(sx), 2) or not np.isfinite(sy).all() or (sy <= 0).any():
                raise ValueError('Selection target invalid')
            sz = self.quantiles.transform(sx[:, :22])
            sb = torch.tensor(sx[:, 22:], dtype=DTYPE) if self.residual else None
        else:
            sz = sb = sy = None
        curves, best, chosen, state = [], -float('inf'), steps, None
        epoch_gradients = dict(routing=0., response=0., batches=0)

        def checkpoint(step):
            nonlocal best, chosen, state
            with torch.no_grad():
                prediction = self._prediction(z, base)
                diagnostics = []
                for index, (layer, coordinates) in enumerate(self.net.inputs(z)):
                    selector = entmax15(layer.selector)
                    comparison = layer.comparisons(coordinates)
                    weights = choice_mass(comparison)
                    changes = {k: float((v-initial_routing[index][k]).square().sum().sqrt())
                               for k, v in layer.named_parameters() if k != 'response'}
                    exact = all(torch.equal(v, initial_routing[index][k])
                                for k, v in layer.named_parameters() if k != 'response')
                    diagnostics.append(dict(layer=index, routing_parameter_motion=changes,
                         routing_exactly_initial=exact, routing_trainable=self.learned,
                         selector_zero_fraction=float((selector == 0).double().mean()),
                         selector_entropy=float(-(selector*selector.clamp_min(1e-12).log()).sum(-1).mean()),
                         saturated_gate_fraction=float(((comparison == 0)|(comparison == 1)).double().mean()),
                         route_probability_sum_max_error=float((weights.sum(-1)-1).abs().max()),
                         leaf_response_RMS=float(layer.response.square().mean().sqrt()),
                         minimum_scale=float(layer.log_scale.exp().min())))
                    if not self.learned and not exact:
                        raise ValueError('Fixed-routing control moved')
                normalized = (prediction-target)/self.unit_tensor
                loss = normalized[:, 1].abs().mean() if self.residual else normalized.abs().mean()
                row = dict(step=step, training=metric(y, prediction.numpy()), fit_normalized_MAE=float(loss),
                           origin=self.cfg['origin'], routing=self.cfg['routing'], hierarchical=self.hierarchical,
                           diagnostics=diagnostics, FIT_floor_fraction=float((prediction == 1e-6).double().mean()),
                           last_epoch_gradient_norm_sums=dict(epoch_gradients),
                           original_Iron_exact=bool(torch.equal(prediction[:, 0], base[:, 0])) if self.residual else None,
                           preprocessing_FIT_only=True)
                if active_selection is not None:
                    sp = self._prediction(sz, sb).numpy()
                    row['selection'] = metric(sy, sp)
                    row['train_selection_score_gap'] = row['training']['score']-row['selection']['score']
                    if row['selection']['score'] > best:
                        best, chosen = row['selection']['score'], step
                        state = copy.deepcopy(self.net.state_dict())
                curves.append(row)

        checkpoint(0)
        for epoch in range(1, steps+1):
            epoch_gradients = dict(routing=0., response=0., batches=0)
            order = rng.permutation(len(x))
            for start in range(0, len(x), 256):
                idx = order[start:start+256]
                optimizer.zero_grad(set_to_none=True)
                pred = self._prediction(z[idx], base[idx] if self.residual else None)
                error = (pred-target[idx])/self.unit_tensor
                loss = error[:, 1].abs().mean() if self.residual else error.abs().mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError('Table FIT loss is nonfinite')
                loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.net.parameters()):
                    raise FloatingPointError('Table gradient nonfinite')
                for name, parameter in self.net.named_parameters():
                    if parameter.grad is not None:
                        group = 'response' if name.endswith('response') else 'routing'
                        epoch_gradients[group] += float(parameter.grad.norm())
                epoch_gradients['batches'] += 1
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
                    supplied_baseline_requires_row_excluded_FIT=self.residual,
                    query_baseline_must_use_FIT_only_teacher=self.residual,
                    no_teacher_or_data_files_read=True, source='from-scratch NODE-inspired decision tables',
                    complete_author_NODE_reproduction=False, one_cpu_thread=True)

    def predict(self, x):
        x = validate(x, self.residual)
        if self.residual and self.chosen == 0:
            return x[:, 22:].copy()
        with torch.no_grad():
            base = torch.tensor(x[:, 22:], dtype=DTYPE) if self.residual else None
            return self._prediction(self.quantiles.transform(x[:, :22]), base).numpy()


def create(cfg):
    return ObliviousRegressor(cfg)


def recommended_configs():
    common = dict(method='oblivious_tables', max_steps=64)
    return [dict(common, id='O_fixed_direct', origin='direct', routing='fixed'),
            dict(common, id='O_learned_direct', origin='direct', routing='learned'),
            dict(common, id='O_fixed_time', origin='residual', routing='fixed'),
            dict(common, id='O_learned_time', origin='residual', routing='learned'),
            dict(common, id='O_hier_direct', origin='direct', routing='learned', hierarchical=True),
            dict(common, id='O_hier_time', origin='residual', routing='learned', hierarchical=True)]

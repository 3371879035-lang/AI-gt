"""Fit-X-only nonlinear decorrelation weights; finite physical-Time regression.

Independent CPU formula adaptation of stable sample reweighting. The predictor
retains the already tested parent-affine MLP form; novelty is its fit measure.
No claim of causal feature discovery, StableNet reproduction or score gain.
"""
import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

FIXED = dict(width=64, max_epochs=32, weight_steps=64, learning_rate=.001,
             weight_learning_rate=.05, concentration_penalty=.01,
             rff_per_field=2, rff_seed=2026100309,
             objective='weighted_physical_Time_L1', update_scope='full_fit',
             target_order=['Iron', 'Time'])
ARMS = ('uniform', 'decorrelated')


def native_contract():
    if torch.get_num_threads() != 1 or torch.get_num_interop_threads() != 1:
        raise RuntimeError('SOURCE requires native1 and interop1 before numerical entry')


def digest(value):
    return hashlib.sha256(np.asarray(value, dtype='<f8').tobytes()).hexdigest()


class Prep:
    def __init__(self, x, names):
        self.names = list(names)
        if len(self.names) != x.shape[1] or len(set(self.names)) != len(self.names):
            raise ValueError('Unique matching field names required')
        self.cat = self.names.index('spout_no')
        self.num = [i for i in range(len(names)) if i != self.cat]
        clean = np.where(np.isfinite(x), x, np.nan)
        self.center = np.array([np.nanmedian(v) if np.isfinite(v).any() else 0.
                                for v in clean.T])
        filled = np.where(np.isfinite(x), x, self.center)
        self.scale = np.maximum(filled[:, self.num].std(0), 1e-6)
        self.levels = sorted(set(filled[:, self.cat].tolist()))

    def transform(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(self.names):
            raise ValueError('Frozen feature schema required')
        f = np.where(np.isfinite(x), x, self.center)
        categorical = np.column_stack([f[:, self.cat] == v for v in self.levels])
        continuous = np.tanh((f[:, self.num] - self.center[self.num]) / (2 * self.scale))
        return np.c_[continuous, categorical, ~categorical.any(1)].astype(np.float64)

    def state(self):
        return dict(names=self.names, cat=self.cat, num=self.num,
                    center=self.center.tolist(), scale=self.scale.tolist(), levels=self.levels)

    @classmethod
    def restore(cls, state):
        p = cls.__new__(cls)
        p.__dict__.update(state)
        p.center = np.asarray(p.center, dtype=np.float64)
        p.scale = np.asarray(p.scale, dtype=np.float64)
        return p


def rff_features(continuous):
    """Fixed current-fit scalar-field maps; no parent, y, category or query X."""
    x = np.asarray(continuous, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] < 2 or not np.isfinite(x).all():
        raise ValueError('At least two finite continuous fields')
    rng = np.random.default_rng(FIXED['rff_seed'])
    frequencies = rng.normal(size=(x.shape[1], 2))
    phases = rng.uniform(0, 2 * np.pi, size=(x.shape[1], 2))
    mapped = np.cos(x[:, :, None] * frequencies[None] + phases[None])
    mapped = mapped.reshape(len(x), -1)
    center = mapped.mean(0)
    scale = mapped.std(0)
    active = scale > 1e-10
    features = (mapped - center) / np.where(active, scale, 1.)
    features[:, ~active] = 0.
    fields = np.repeat(np.arange(x.shape[1]), 2)
    mask = (fields[:, None] != fields[None, :]) & active[:, None] & active[None, :]
    return torch.from_numpy(features), torch.from_numpy(mask), dict(
        rff_seed=FIXED['rff_seed'], per_field=2, active_columns=int(active.sum()),
        compared_entries=int(mask.sum()), feature_sha256=digest(features),
        current_fit_normalization_only=True, excludes_spout_parent_targets_query=True)


def probabilities(logits):
    # Projection below guarantees .5 <= exp(logit) <= 2. Relative weights
    # therefore lie in [.25,4], sum to N and ESS >= N/4. No labels enter.
    q = logits.exp()
    return q / q.sum()


def decorrelation_objective(features, mask, p):
    mean = (p[:, None] * features).sum(0)
    covariance = features.T @ (p[:, None] * features) - mean[:, None] * mean[None, :]
    dependence = covariance[mask].square().mean() if mask.any() else covariance.sum() * 0.
    concentration = (len(p) * p - 1.).square().mean()
    return dependence + FIXED['concentration_penalty'] * concentration, dependence, concentration


def fit_weights(continuous, callback=None):
    native_contract()
    features, mask, detail = rff_features(continuous)
    logits = torch.zeros(len(features), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([logits], lr=FIXED['weight_learning_rate'])
    trajectory = []
    for step in range(FIXED['weight_steps'] + 1):
        if callback:
            callback()
        p = probabilities(logits)
        loss, dependence, concentration = decorrelation_objective(features, mask, p)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite X-only weight objective')
        trajectory.append(dict(step=step, objective=float(loss.detach()),
                               dependence=float(dependence.detach()),
                               concentration=float(concentration.detach())))
        if step == FIXED['weight_steps']:
            break
        optimizer.zero_grad()
        loss.backward()
        if not torch.isfinite(logits.grad).all():
            raise FloatingPointError('Nonfinite X-only weight gradient')
        optimizer.step()
        with torch.no_grad():
            logits.clamp_(-math.log(2.), math.log(2.))
    weights = (len(features) * p.detach()).numpy()
    if not np.isfinite(weights).all() or weights.min() < .25 - 1e-12 or weights.max() > 4 + 1e-12:
        raise ValueError('Declared weight bounds violated')
    return weights, dict(**detail, optimizer_steps=64, training_weight_VJPs=64,
                         weights_sha256=digest(weights), weight_min=float(weights.min()),
                         weight_max=float(weights.max()), weight_mean=float(weights.mean()),
                         ESS=float(weights.sum() ** 2 / np.square(weights).sum()),
                         weight_trajectory=trajectory, convergence_proved=False,
                         trained_on_X_only=True, labels_and_parent_used=False)


class Net(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(width, 64, dtype=torch.float64), nn.SiLU(),
                                  nn.Linear(64, 64, dtype=torch.float64), nn.SiLU())
        self.head = nn.Linear(64, 2, dtype=torch.float64)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        return self.head(self.body(x))


class Model:
    def __init__(self, config, prep, center, scale, net=None):
        self.config, self.prep, self.center, self.scale, self.net = config, prep, center, scale, net

    def predict(self, x, parent):
        native_contract()
        p = np.asarray(parent, dtype=np.float64).copy()
        if p.shape != (len(x), 2) or not np.isfinite(p).all() or (p <= 0).any():
            raise ValueError('Positive matched Nx2 parent required')
        if self.net is not None:
            with torch.no_grad():
                value = self.net(torch.from_numpy(self.prep.transform(x))).numpy()
            raw = p[:, 1] + value[:, 0] * (p[:, 1] - self.center) + self.scale * value[:, 1]
            if not np.isfinite(raw).all():
                raise FloatingPointError('Finite physical Time required')
            p[:, 1] = np.maximum(raw, 1e-6)
        return p

    def save(self, path):
        torch.save(dict(schema='fitX_decorrelation_v1', config=self.config,
                        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                        prep=self.prep.state(), center=self.center, scale=self.scale,
                        weights=None if self.net is None else self.net.state_dict()), path)

    @classmethod
    def load(cls, path):
        native_contract()
        s = torch.load(path, map_location='cpu', weights_only=True)
        expected = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        if s['schema'] != 'fitX_decorrelation_v1' or s['source_sha256'] != expected:
            raise ValueError('Source-bound artifact schema required')
        if any(s['config'].get(k) != v for k, v in FIXED.items()) or s['config']['arm'] not in ARMS:
            raise ValueError('Fixed scientific recipe required')
        prep = Prep.restore(s['prep'])
        net = None
        if s['weights'] is not None:
            net = Net(len(prep.num) + len(prep.levels) + 1)
            net.load_state_dict(s['weights'])
            net.eval()
        return cls(s['config'], prep, s['center'], s['scale'], net)


def fit_predict(config, x, y, parent, query_x, query_parent, names, seed,
                selection_y=None, selected_settings=None, callback=None):
    native_contract()
    if set(config) != {'arm'} or config['arm'] not in ARMS:
        raise ValueError('Exactly one declared arm; no parameter menu')
    if (selection_y is None) == (selected_settings is None):
        raise ValueError('Inner bookend evaluation XOR frozen ownfit')
    c = {**FIXED, 'arm': config['arm']}
    x, y, parent = [np.asarray(v, dtype=np.float64) for v in (x, y, parent)]
    if x.ndim != 2 or len(x) < 4 or y.shape != (len(x), 2) or parent.shape != y.shape:
        raise ValueError('Current fit schema required')
    if not np.isfinite(y).all() or not np.isfinite(parent).all() or (y <= 0).any() or (parent <= 0).any():
        raise ValueError('Positive current-fit labels and legal OOF parent required')
    if selected_settings is not None:
        if any(selected_settings.get(k) != v for k, v in c.items()):
            raise ValueError('Same source arm and all fixed settings required')
        epochs = selected_settings.get('epochs')
        if type(epochs) is not int or epochs not in (0, 32):
            raise ValueError('Only parent0 or fixed32 endpoint may refit')
        budget = epochs
    else:
        inner = np.asarray(selection_y, dtype=np.float64)
        if inner.shape != (len(query_x), 2) or not np.isfinite(inner).all() or (inner <= 0).any():
            raise ValueError('Legal inner labels required for bookend only')
        budget = 32
    prep = Prep(x, names)
    tx = prep.transform(x)
    center = float(np.median(y[:, 1]))
    scale = max(float(np.median(np.abs(y[:, 1] - center))), 1e-6)
    model = Model(c, prep, center, scale)
    curves = [dict(epoch=0, fit_time_mae_min=float(np.abs(parent[:, 1] - y[:, 1]).mean()))]
    parent_inner = None
    if selection_y is not None:
        parent_inner = float(np.abs(model.predict(query_x, query_parent)[:, 1] - inner[:, 1]).mean())
        curves[0]['selection_time_mae_min'] = parent_inner
    terminal = model
    weight_detail = dict(optimizer_steps=0, training_weight_VJPs=0,
                         reason='ownrefit_selected_parent0_skips_both_optimizers')
    initial_hash = None
    used_weight_hash = None
    gradient_norms = []
    if budget:
        # Both arms execute the SAME 64 X-only updates. Only the weights used
        # for the supervised risk differ. No feature/label/teacher reselection.
        learned_weights, weight_detail = fit_weights(tx[:, :len(prep.num)], callback)
        used_weights = learned_weights if c['arm'] == 'decorrelated' else np.ones(len(x))
        used_weight_hash = digest(used_weights)
        torch.manual_seed(int(seed))
        net = Net(tx.shape[1])
        initial_hash = hashlib.sha256(b''.join(v.numpy().tobytes() for v in net.state_dict().values())).hexdigest()
        work = Model(c, prep, center, scale, net)
        if not np.array_equal(work.predict(x, parent), parent):
            raise ValueError('Bitwise parent identity initialization required')
        optimizer = torch.optim.Adam(net.parameters(), lr=FIXED['learning_rate'])
        z, p, truth, weights = [torch.from_numpy(v) for v in (tx, parent[:, 1], y[:, 1], used_weights)]
        for epoch in range(1, budget + 1):
            if callback:
                callback()
            optimizer.zero_grad()
            value = net(z)
            raw = p + value[:, 0] * (p - center) + scale * value[:, 1]
            row_losses = (raw.clamp(min=1e-6) - truth).abs() / center
            loss = (weights * row_losses).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Finite weighted physical risk required')
            loss.backward()
            norm = float(nn.utils.clip_grad_norm_(net.parameters(), 5.))
            if not math.isfinite(norm):
                raise FloatingPointError('Finite supervised gradients required')
            gradient_norms.append(norm)
            optimizer.step()
            train_prediction = work.predict(x, parent)
            curves.append(dict(epoch=epoch, supervised_optimizer_updates=epoch,
                               fit_time_mae_min=float(np.abs(train_prediction[:, 1] - y[:, 1]).mean()),
                               weighted_fit_time_mae_min=float(np.mean(used_weights * np.abs(train_prediction[:, 1] - y[:, 1]))),
                               pre_update_weighted_objective=float(loss.detach())))
        terminal = copy.deepcopy(work)
        model = work
        if selection_y is not None:
            endpoint = float(np.abs(work.predict(query_x, query_parent)[:, 1] - inner[:, 1]).mean())
            curves[-1]['selection_time_mae_min'] = endpoint
            if endpoint >= parent_inner:
                model = Model(c, prep, center, scale)
    chosen = 0 if model.net is None else budget
    diagnostics = dict(fit_rows=len(x), actual_passes=budget, optimizer_updates=budget,
                       training_primary_VJPs=budget,
                       weight_optimizer_updates=weight_detail['optimizer_steps'],
                       training_weight_VJPs=weight_detail['training_weight_VJPs'],
                       extra_diagnostic_VJPs=0, initial_parameter_sha256=initial_hash,
                       used_weights_sha256=used_weight_hash, weight_learning=weight_detail,
                       prep_fingerprint=hashlib.sha256(json.dumps(prep.state(), sort_keys=True).encode()).hexdigest(),
                       fullbatch=True, inner_eligible_checkpoints=[0, 32],
                       inner_targets_never_in_optimization=True, query_X_never_in_weight_or_predictor_fit=True,
                       fit_weights_depend_on_X_only=True, weight_graph_detached_from_predictor=True,
                       fit_targets_only_current_fit=True, Iron_serving_bitwise_parent=True,
                       sample_weights_never_serve=True, supervised_gradient_norms=gradient_norms,
                       convergence_proved=False, no_causal_independence_claim=True)
    return dict(model=model, learned_model=terminal, terminal_model=terminal,
                prediction=model.predict(query_x, query_parent), train_prediction=model.predict(x, parent),
                selected_settings={**c, 'epochs':chosen}, curves=curves, diagnostics=diagnostics)

"""Bounded CPU learners for fold-local research; no IDs, evaluation labels or weights.

This is a small configurable research space, not an implementation of published
FT-Transformer/TabM. All preprocessing and teacher fits see training rows only.
"""
from __future__ import annotations

import time
import warnings
import hashlib
import importlib.util
from pathlib import Path
import sys
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import pairwise_distances
from threadpoolctl import threadpool_limits

FAMILIES = ('resmlp', 'feature_attention', 'rff_ridge', 'local_ridge', 'spline_interactions', 'residual_mlp')
TARGETS = ('raw', 'log', 'latent', 'rate')
REPRESENTATIONS = ('standard', 'pressure', 'fourier')
PARAMETER_EFFECTS = {
    'depth': 'residual/attention blocks; RFF bandwidth; spline knots; local neighborhood size',
    'width': 'neural hidden width; RFF features=4*width; local neighborhood size; spline interaction count=width//8',
    'epochs': 'exact neural optimization epochs (no evaluation-driven stopping); inactive for non-neural families',
    'ridge': 'ridge alpha or neural weight decay=0.0001*ridge',
    'target': 'train-normalized raw/log/latent(log Iron-.35 log Time)/log rate coordinates',
    'representation': 'train-standardized raw, pressure interactions, or sin/cos expansion',
    'lr': 'neural AdamW learning rate; inactive for non-neural families',
    'batch_size': 'neural optimization batch size; inactive for non-neural families',
    'teacher_kind': 'residual_mlp only: generic spline or retrained historical V16 IMQ/pressure-Time components',
}


class Representation:
    def __init__(self, kind='standard', feature_names=None):
        self.kind, self.names = kind, feature_names

    def fit(self, x):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            self.median = np.nanmedian(np.where(np.isfinite(x), x, np.nan), axis=0)
        self.median = np.nan_to_num(self.median)
        clean = self._clean(x)
        self.base = StandardScaler().fit(clean)
        names = self.names or [''] * x.shape[1]
        self.pressure_indices = [i for i, name in enumerate(names) if 'press' in name.lower() or '压' in name]
        self.pressure_fallback = not self.pressure_indices
        self.pressure_indices = (self.pressure_indices or list(range(min(4, x.shape[1]))))[:6]
        self.output = StandardScaler().fit(self._expand(self.base.transform(clean)))
        return self

    def _clean(self, x):
        return np.where(np.isfinite(x), x, self.median)

    def _expand(self, z):
        z = np.clip(z, -20, 20)
        if self.kind == 'standard':
            return z
        if self.kind == 'fourier':
            return np.column_stack([z, np.sin(z), np.cos(z)])
        p = z[:, self.pressure_indices]
        # Bounded standardized interactions, not inferred physical pressure units.
        extras = [p * p, np.tanh(p)]
        for i in range(p.shape[1]):
            for j in range(i):
                extras.append((p[:, i] * p[:, j])[:, None])
                extras.append((p[:, i] - p[:, j])[:, None])
        return np.column_stack([z] + extras)

    def transform(self, x):
        return self.output.transform(self._expand(self.base.transform(self._clean(x)))).astype(np.float32)


class TargetTransform:
    def __init__(self, kind):
        self.kind = kind

    def coordinates(self, y):
        if self.kind == 'raw':
            return y
        z = np.log(y).copy()
        if self.kind in ('latent', 'rate'):
            z[:, 0] -= (0.35 if self.kind == 'latent' else 1.0) * z[:, 1]
        return z

    def fit(self, y):
        self.mean = self.coordinates(y).mean(axis=0)
        self.scale = np.maximum(self.coordinates(y).std(axis=0), 1e-6)
        self.loss_scale = np.maximum(np.mean(y, axis=0), 1e-6)
        return self

    def encode(self, y):
        return ((self.coordinates(y) - self.mean) / self.scale).astype(np.float32)

    def decode(self, z):
        a = z * self.scale + self.mean
        if self.kind == 'raw':
            return a
        a = a.copy()
        if self.kind in ('latent', 'rate'):
            a[:, 0] += (0.35 if self.kind == 'latent' else 1.0) * a[:, 1]
        return np.exp(np.clip(a, -30, 30))


def _spline_features(x, xe, depth, width):
    spline = SplineTransformer(n_knots=3 + depth, degree=3, include_bias=False, extrapolation='linear')
    a, b = spline.fit_transform(x), spline.transform(xe)
    # Fixed lexicographic interactions require no label-based selection.
    pairs = [(i, j) for i in range(x.shape[1]) for j in range(i)][:max(1, width // 8)]
    if pairs:
        a = np.column_stack([a] + [x[:, i] * x[:, j] for i, j in pairs])
        b = np.column_stack([b] + [xe[:, i] * xe[:, j] for i, j in pairs])
    scaler = StandardScaler().fit(a)
    return scaler.transform(a), scaler.transform(b)


def _teacher(x, y, xe, ridge, depth, width):
    """One fit, including fold-local preprocessing; predicts positive raw targets."""
    rep = Representation().fit(x)
    a, b = _spline_features(rep.transform(x), rep.transform(xe), depth, width)
    target = TargetTransform('latent').fit(y)
    model = Ridge(alpha=ridge).fit(a, target.encode(y))
    return target.decode(model.predict(b))


def _history_components():
    """Load pinned repository source, not a saved full-data fitted teacher."""
    source_dir = Path(__file__).resolve().parent.parent / 'v20y_final_20260926'
    sys.path.insert(0, str(source_dir)) if str(source_dir) not in sys.path else None
    import core
    if Path(core.__file__).resolve() != (source_dir / 'core.py').resolve():
        raise RuntimeError('Historical core module origin mismatch')
    name = '_massdream_frozen_v16_components'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, source_dir / 'v16_pipeline.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    hashes = {str(p.name): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in [source_dir / 'v16_pipeline.py', source_dir / 'core.py', source_dir / 'additive.py']}
    return sys.modules[name], list(core.ALL_FEATURES), hashes


def _teacher_v16(x, y, xe, feature_names):
    import pandas as pd
    module, required, _ = _history_components()
    if feature_names is None or list(feature_names) != required:
        raise ValueError('v16_components requires exact historical ALL_FEATURES names/order')
    if not np.isfinite(x).all() or not np.isfinite(xe).all():
        raise ValueError('v16_components requires finite historical input features')
    train = pd.DataFrame(x, columns=required)
    evaluation = pd.DataFrame(xe, columns=required)
    joint_model = module.IMQJointBasis().fit(train, np.log(y))
    time_model = module.PSplineTime().fit(train, np.log(y[:, 1]))
    global _EXPORT_TEACHER_MODELS
    _EXPORT_TEACHER_MODELS = (joint_model, time_model)
    joint = joint_model.predict(evaluation)
    log_time = time_model.predict_log(evaluation)
    return np.exp(np.column_stack([joint[:, 0] - .35 * joint[:, 1] + .35 * log_time, log_time]))


def _neural(x, y, xe, transform, family, depth, width, epochs, ridge, lr, batch_size, seed, teacher_train=None, teacher_eval=None):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.manual_seed(seed)

    class ResidualBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 2), nn.GELU(), nn.Linear(width * 2, width))
        def forward(self, h):
            return h + self.net(h) / np.sqrt(2)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.attention = family == 'feature_attention'
            if self.attention:
                self.feature_weight = nn.Parameter(torch.randn(x.shape[1], width) * .05)
                self.feature_bias = nn.Parameter(torch.randn(x.shape[1], width) * .05)
                layer = nn.TransformerEncoderLayer(width, nhead=4, dim_feedforward=width * 2, dropout=0, activation='gelu', batch_first=True, norm_first=True)
                self.blocks = nn.TransformerEncoder(layer, num_layers=depth + 1, enable_nested_tensor=False)
            else:
                self.input = nn.Linear(x.shape[1], width)
                self.blocks = nn.Sequential(*[ResidualBlock() for _ in range(depth + 1)])
            self.head = nn.Linear(width, 2)
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
            self.skip = nn.Linear(x.shape[1], 2, bias=False)
            nn.init.zeros_(self.skip.weight)
        def forward(self, a):
            if self.attention:
                h = a[:, :, None] * self.feature_weight + self.feature_bias
                h = self.blocks(h).mean(dim=1)
            else:
                h = self.blocks(torch.nn.functional.gelu(self.input(a)))
            return self.head(h) + self.skip(a)

    teacher_z = np.zeros((len(y), 2), np.float32) if teacher_train is None else transform.encode(teacher_train)
    teacher_e = np.zeros((len(xe), 2), np.float32) if teacher_eval is None else transform.encode(teacher_eval)
    if teacher_train is not None:
        x, xe = np.column_stack([x, teacher_z]), np.column_stack([xe, teacher_e])
    model = Net()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=ridge * 1e-4)
    tx, ty = torch.from_numpy(x.astype(np.float32)), torch.tensor(y, dtype=torch.float32)
    tt = torch.from_numpy(teacher_z)
    mean = torch.tensor(transform.mean, dtype=torch.float32)
    scale = torch.tensor(transform.scale, dtype=torch.float32)
    loss_scale = torch.tensor(transform.loss_scale, dtype=torch.float32)

    def decode(z):
        a = z * scale + mean
        if transform.kind == 'raw':
            return a
        if transform.kind in ('latent', 'rate'):
            coeff = .35 if transform.kind == 'latent' else 1.
            a = torch.stack([a[:, 0] + coeff * a[:, 1], a[:, 1]], dim=1)
        return torch.exp(torch.clamp(a, -25, 25))

    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        model.train()
        for start in range(0, len(x), batch_size):
            # Permutation generated once per epoch below, including last short batch.
            if start == 0:
                order = rng.permutation(len(x))
            ix = order[start:start + batch_size]
            prediction = decode(model(tx[ix]) + tt[ix])
            loss = torch.mean(torch.abs(prediction - ty[ix]) / loss_scale)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
    model.eval()
    with torch.no_grad():
        out = []
        for start in range(0, len(xe), batch_size):
            out.append(model(torch.tensor(xe[start:start + batch_size], dtype=torch.float32)).numpy())
        z = np.concatenate(out) + teacher_e
    global _EXPORT_NEURAL
    _EXPORT_NEURAL = {'state_dict': {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}, 'input_dim': x.shape[1], 'width': width, 'depth': depth}
    return transform.decode(z), {'actual_epochs': epochs, 'trainable_parameters': sum(p.numel() for p in model.parameters()), 'optimization_steps': epochs * int(np.ceil(len(x) / batch_size)), 'loss': 'raw_target_normalized_MAE', 'early_stopping': False}


def fit_predict(recipe, X_train, y_train, X_eval, seed=260926, feature_names=None):
    """Return positive predictions and honest computational/accounting metadata.

    Metadata/lineage keys are allowed, but only computational keys listed in
    PARAMETER_EFFECTS affect training. Inactive keys are explicitly reported.
    """
    start = time.perf_counter()
    x, y, xe = (np.asarray(v, dtype=np.float64) for v in (X_train, y_train, X_eval))
    if x.ndim != 2 or xe.ndim != 2 or x.shape[1] != xe.shape[1] or y.shape != (len(x), 2) or len(x) < 6 or len(xe) < 1:
        raise ValueError('Expected matching 2D features, >=6 training rows and positive Nx2 targets')
    if not np.all(np.isfinite(y)) or np.any(y <= 0):
        raise ValueError('Targets must be finite and strictly positive')
    if feature_names is not None and len(feature_names) != x.shape[1]:
        raise ValueError('feature_names must match input width')
    family, target, representation = recipe.get('family', 'resmlp'), recipe.get('target', 'latent'), recipe.get('representation', 'standard')
    if family not in FAMILIES or target not in TARGETS or representation not in REPRESENTATIONS:
        raise ValueError('Unknown family, target or representation')
    depth, width, epochs = int(recipe.get('depth', 0)), int(recipe.get('width', 64)), int(recipe.get('epochs', 120))
    ridge, lr, batch_size = float(recipe.get('ridge', 1.)), float(recipe.get('lr', .001)), int(recipe.get('batch_size', 256))
    if depth not in range(3) or width not in (64, 128) or not (1 <= epochs <= 1000) or ridge <= 0 or not 0 < lr < .1 or batch_size < 1:
        raise ValueError('Recipe exceeds bounded learner parameter domain')
    neural = family in ('resmlp', 'feature_attention', 'residual_mlp')
    teacher_kind = recipe.get('teacher_kind', 'spline')
    if teacher_kind not in ('spline', 'v16_components'):
        raise ValueError('Unknown teacher_kind')
    # Shared linear estimators commute with invertible linear log-coordinate
    # changes. Do not count latent/rate as novel non-neural experiments.
    effective_target = target if neural or target == 'raw' else 'log'
    meta = {'family': family, 'target': target, 'effective_target': effective_target, 'representation': representation, 'seed': int(seed), 'train_rows': len(x), 'fit_count': 1, 'teacher_fit_count': 0, 'actual_epochs': 0, 'trainable_parameters': None, 'inactive_parameters': ([] if neural else ['epochs', 'lr', 'batch_size']) + ([] if family == 'residual_mlp' else ['teacher_kind']), 'parameter_effects': PARAMETER_EFFECTS, 'teacher_oof': False}
    with threadpool_limits(limits=1):
        rep = Representation(representation, feature_names).fit(x)
        a, b = rep.transform(x), rep.transform(xe)
        tf = TargetTransform(effective_target).fit(y)
        global _EXPORT_PREPROCESSING
        _EXPORT_PREPROCESSING = (rep, tf)
        z = tf.encode(y)
        meta.update({'input_dimensions': x.shape[1], 'represented_dimensions': a.shape[1], 'preprocessing_mean': rep.base.mean_.tolist(), 'preprocessing_scale': rep.base.scale_.tolist(), 'pressure_interaction_fallback': bool(rep.pressure_fallback and representation == 'pressure')})
        if neural:
            teacher_train = teacher_eval = None
            if family == 'residual_mlp':
                teacher_train = np.empty_like(y)
                teacher_start = time.perf_counter()
                trace = []
                covered = np.zeros(len(y), dtype=int)
                def teacher_fit(tx, ty, ex):
                    return _teacher_v16(tx, ty, ex, feature_names) if teacher_kind == 'v16_components' else _teacher(tx, ty, ex, ridge, depth, width)
                for tr, va in KFold(3, shuffle=True, random_state=seed).split(x):
                    teacher_train[va] = teacher_fit(x[tr], y[tr], x[va])
                    covered[va] += 1
                    trace.append({'train_rows': len(tr), 'validation_rows': len(va), 'overlap': len(set(tr) & set(va)),
                                  'train_indices_sha256': hashlib.sha256(tr.astype('<i8').tobytes()).hexdigest(),
                                  'validation_indices_sha256': hashlib.sha256(va.astype('<i8').tobytes()).hexdigest()})
                if not np.all(covered == 1):
                    raise RuntimeError('Teacher OOF coverage incomplete')
                teacher_eval = teacher_fit(x, y, xe)
                components = 8 if teacher_kind == 'v16_components' else 4
                meta.update({'teacher_kind': teacher_kind, 'teacher_fit_count': 4, 'teacher_component_fit_count': components,
                             'fit_count': components + 1, 'teacher_oof': True, 'teacher_oof_trace': trace,
                             'teacher_oof_coverage_exactly_once': True, 'teacher_seconds': time.perf_counter() - teacher_start,
                             'teacher_family': 'V16_joint_IMQ_and_pressure_Time_components_retrained' if teacher_kind == 'v16_components' else 'fold_local_latent_spline_ridge'})
                if teacher_kind == 'v16_components':
                    meta['teacher_source_sha256'] = _history_components()[2]
                    meta['teacher_limit'] = 'Retrains two historical components only; not the complete V16 or V20Y champion and no full-data saved weights.'
            pred, detail = _neural(a, y, b, tf, family, depth, width, epochs, ridge, lr, batch_size, seed, teacher_train, teacher_eval)
            meta.update(detail)
        elif family == 'rff_ridge':
            rng = np.random.default_rng(seed)
            size = width * 4
            w = rng.normal(size=(a.shape[1], size)) / np.sqrt(a.shape[1]) * (0.5 + depth * .75)
            phase = rng.uniform(0, 2 * np.pi, size)
            fa = np.column_stack([a, np.cos(a @ w + phase) * np.sqrt(2 / size)])
            fb = np.column_stack([b, np.cos(b @ w + phase) * np.sqrt(2 / size)])
            model = Ridge(alpha=ridge).fit(fa, z)
            pred = tf.decode(model.predict(fb))
            meta['basis_features'] = fa.shape[1]
        elif family == 'spline_interactions':
            fa, fb = _spline_features(a, b, depth, width)
            model = Ridge(alpha=ridge).fit(fa, z)
            pred = tf.decode(model.predict(fb))
            meta['basis_features'] = fa.shape[1]
        else:
            # Query-dependent locally weighted linear fits; expensive counts explicit.
            k = min(len(a), width * (depth + 2))
            distance = pairwise_distances(b, a, metric='sqeuclidean')
            p = []
            for row, d in zip(b, distance):
                ix = np.argpartition(d, k - 1)[:k]
                weights = np.exp(-d[ix] / max(float(np.median(d[ix])), 1e-8))
                model = Ridge(alpha=ridge).fit(a[ix], z[ix], sample_weight=weights)
                p.append(model.predict(row[None])[0])
            pred = tf.decode(np.asarray(p))
            meta.update({'fit_count': len(b), 'local_neighborhood': k})
        # Identical train-derived operational bounds for every family.
        lo, hi = y.min(axis=0) * .2, y.max(axis=0) * 5.
        if not np.all(np.isfinite(pred)):
            raise FloatingPointError('Learner produced non-finite predictions')
        meta['clipped_prediction_values'] = int(np.sum((pred < lo) | (pred > hi)))
        pred = np.clip(pred, lo, hi)
        meta['prediction_bounds'] = [lo.tolist(), hi.tolist()]
    meta['runtime_seconds'] = time.perf_counter() - start
    return pred, meta

"""Small-data structural learners with fold-local preprocessing and teacher fits.

The historical V13/V16 source supplies useful inductive biases, not fitted weights:
compact target-specific features, smooth main effects, specified interactions,
and cross-target teacher predictions. No outer evaluation labels enter this API.
"""
from __future__ import annotations

import hashlib
import importlib.util
from numbers import Integral, Real
from pathlib import Path
import sys
import time

import numpy as np
from scipy.linalg import block_diag, solve
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.kernel_approximation import Nystroem, RBFSampler
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import SplineTransformer, StandardScaler
from threadpoolctl import threadpool_limits

ALL_FEATURES = ['air_volume', 'cold_air_press', 'hot_air_press', 'oxygen',
    'hot_air_temp', 'coal_rate', 'humidity', 'gas_rate', 'furnace_top_press',
    'upper_press_diff', 'lower_press_diff', 'total_press_diff', 'air_press_ratio',
    'furnace_top_temp_avg', 'air_speed', 'furnace_throat_temp', 'pig',
    'all_quality', 'consumption', 'fuel_rate', 'coke_rate', 'spout_no']
IRON_COLUMNS = ['air_volume', 'oxygen', 'pig', 'total_press_diff', 'consumption',
    'fuel_rate', 'furnace_throat_temp', 'hot_air_temp', 'all_quality',
    'lower_press_diff', 'coal_rate', 'air_press_ratio']
TIME_COLUMNS = ['total_press_diff', 'upper_press_diff', 'lower_press_diff',
    'furnace_throat_temp', 'hot_air_temp', 'coal_rate', 'all_quality',
    'air_press_ratio', 'spout_no', 'coke_rate']
IRON_PAIRS = [('fuel_rate', 'all_quality'), ('coal_rate', 'all_quality')]
TIME_PAIRS = [('coal_rate', 'all_quality'), ('lower_press_diff', 'coke_rate'),
    ('upper_press_diff', 'coke_rate')]
FAMILIES = ('shape_additive', 'kernel_residual')


def _validate_recipe(recipe):
    """Do not silently ignore an agent's purported architecture/training edit."""
    if not isinstance(recipe, dict) or recipe.get('family') not in FAMILIES:
        raise ValueError('Expected a structural family recipe dictionary')
    common = {'family', 'target_scope', 'target', 'ridge', 'loss', 'irls_steps', 'ridge_grid'}
    specific = {'knots', 'pair_knots', 'pair_penalty', 'roughness'} if recipe['family'] == 'shape_additive' else {
        'kernel', 'projection', 'components', 'rank', 'gamma', 'oof_folds'}
    unknown = set(recipe) - common - specific
    if unknown:
        raise ValueError('Unsupported recipe fields: ' + ', '.join(sorted(unknown)))
    integer_fields = {'irls_steps', 'knots', 'pair_knots', 'components', 'rank', 'oof_folds'}
    numeric_fields = {'ridge', 'pair_penalty', 'roughness', 'gamma'}
    for name in integer_fields & set(recipe):
        value = recipe[name]
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError(name + ' must be an integer')
    for name in numeric_fields & set(recipe):
        value = recipe[name]
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError(name + ' must be a finite number')
    grid = recipe.get('ridge_grid', [])
    if not isinstance(grid, (list, tuple)) or any(
        isinstance(a, bool) or not isinstance(a, Real) or not np.isfinite(a) for a in grid):
        raise ValueError('ridge_grid must contain finite numbers')


def _teacher_v16(x, y, xe, feature_names):
    """Retrain two historical components; never load a full-data fitted teacher."""
    path = Path(__file__).resolve().parent.parent / 'massdream_rrsi_v2_20260926' / 'learners.py'
    name = '_overnight_v16_teacher_source'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]._teacher_v16(x, y, xe, feature_names)


def _roughness(n):
    difference = np.diff(np.eye(n), n=2, axis=0)
    return difference.T @ difference


class ShapeDesign:
    def __init__(self, columns, pairs, knots, pair_knots, pair_penalty, roughness):
        self.indices = [ALL_FEATURES.index(c) for c in columns]
        self.pair_indices = [(ALL_FEATURES.index(a), ALL_FEATURES.index(b)) for a, b in pairs]
        self.knots, self.pair_knots = knots, pair_knots
        self.pair_penalty, self.roughness = pair_penalty, roughness

    def fit_transform(self, x):
        self.scaler = StandardScaler().fit(x)
        z = self.scaler.transform(x)
        self.transforms, self.pair_transforms = [], []
        blocks, penalties = [], []
        for j in self.indices:
            if len(np.unique(z[:, j])) <= 2:
                transform = None
                b = z[:, [j]]
            else:
                transform = SplineTransformer(n_knots=self.knots, degree=3,
                    knots='quantile', include_bias=False, extrapolation='constant')
                b = transform.fit_transform(z[:, [j]])
            self.transforms.append(transform)
            blocks.append(b)
            penalties.append(np.eye(b.shape[1]) + self.roughness * _roughness(b.shape[1]))
        for a, b in self.pair_indices:
            ta = SplineTransformer(n_knots=self.pair_knots, degree=2,
                knots='quantile', include_bias=False, extrapolation='constant')
            tb = SplineTransformer(n_knots=self.pair_knots, degree=2,
                knots='quantile', include_bias=False, extrapolation='constant')
            aa, bb = ta.fit_transform(z[:, [a]]), tb.fit_transform(z[:, [b]])
            self.pair_transforms.append((ta, tb))
            blocks.append((aa[:, :, None] * bb[:, None, :]).reshape(len(z), -1))
            na, nb = aa.shape[1], bb.shape[1]
            penalty = np.eye(na * nb) + self.roughness * (
                np.kron(_roughness(na), np.eye(nb)) + np.kron(np.eye(na), _roughness(nb)))
            penalties.append(self.pair_penalty * penalty)
        design = np.column_stack(blocks)
        self.out_scaler = StandardScaler().fit(design)
        # Penalty acts on the standardized coefficient; this deliberately makes
        # smoothing comparable across groups instead of assuming physical units.
        self.penalty = block_diag(*penalties)
        return self.out_scaler.transform(design)

    def transform(self, x):
        z = self.scaler.transform(x)
        blocks = [z[:, [j]] if transformer is None else transformer.transform(z[:, [j]])
                  for j, transformer in zip(self.indices, self.transforms)]
        for (a, b), (ta, tb) in zip(self.pair_indices, self.pair_transforms):
            aa, bb = ta.transform(z[:, [a]]), tb.transform(z[:, [b]])
            blocks.append((aa[:, :, None] * bb[:, None, :]).reshape(len(z), -1))
        return self.out_scaler.transform(np.column_stack(blocks))


class RobustRidge:
    """Deterministic smoothed-L1 IRLS or quadratic fit with an unpenalized intercept."""
    def __init__(self, alpha, loss, steps):
        self.alpha, self.loss, self.steps = alpha, loss, steps

    def fit(self, x, y, penalty=None):
        y = np.asarray(y, float)
        if y.ndim == 1:
            y = y[:, None]
        a = np.column_stack([np.ones(len(x)), x])
        p = np.zeros((a.shape[1], a.shape[1]))
        p[1:, 1:] = np.eye(x.shape[1]) if penalty is None else penalty
        self.coef = np.empty((a.shape[1], y.shape[1]))
        self.trace = []
        for target in range(y.shape[1]):
            weights = np.ones(len(y))
            curve = []
            for _ in range(self.steps if self.loss == 'mae' else 1):
                aw = a * weights[:, None]
                coef = solve(a.T @ aw + self.alpha * p + 1e-9 * np.eye(a.shape[1]),
                             aw.T @ y[:, target], assume_a='pos', check_finite=False)
                residual = y[:, target] - a @ coef
                curve.append(float(np.mean(np.abs(residual))))
                weights = 1 / np.sqrt(residual ** 2 + .02 ** 2)
                weights /= weights.mean()
            self.coef[:, target] = coef
            self.trace.append(curve)
        self.linear_solve_count = sum(map(len, self.trace))
        return self

    def predict(self, x):
        return np.column_stack([np.ones(len(x)), x]) @ self.coef


def _shape_target(recipe, x, y, xe, target):
    columns, pairs = (IRON_COLUMNS, IRON_PAIRS) if target == 0 else (TIME_COLUMNS, TIME_PAIRS)
    design = ShapeDesign(columns, pairs, int(recipe.get('knots', 5)),
                         int(recipe.get('pair_knots', 4)), float(recipe.get('pair_penalty', 20)),
                         float(recipe.get('roughness', 1)))
    a, b = design.fit_transform(x), None
    b = design.transform(xe)
    logarithmic = recipe.get('target', 'raw') == 'log'
    coordinates = np.log(y[:, target]) if logarithmic else y[:, target]
    # Raw default: normalizing by mean(y) aligns train error units with WMAPE.
    center, scale = float(coordinates.mean()), max(float(coordinates.std() if logarithmic else np.mean(y[:, target])), 1e-8)
    model = RobustRidge(float(recipe.get('ridge', 10)), recipe.get('loss', 'mae'),
                        int(recipe.get('irls_steps', 6))).fit(a, (coordinates - center) / scale, design.penalty)
    pt, pe = model.predict(a)[:, 0] * scale + center, model.predict(b)[:, 0] * scale + center
    if logarithmic:
        pt, pe = np.exp(np.clip(pt, -20, 20)), np.exp(np.clip(pe, -20, 20))
    return pt, pe, {'columns': columns, 'pairs': pairs, 'design_width': a.shape[1],
        'coordinate_train_mae_curve': model.trace[0], 'linear_solve_count': model.linear_solve_count,
        'objective': 'smoothed_normalized_raw_MAE' if not logarithmic and recipe.get('loss', 'mae') == 'mae' else f"{recipe.get('target', 'raw')}_{recipe.get('loss', 'mae')}"}


def _shape(recipe, x, y, xe, seed):
    targets = [1] if recipe.get('target_scope', 'both') == 'time' else [0, 1]
    inner_records, inner_fits, inner_solves = [], 0, 0
    selected = dict(recipe)
    grid = recipe.get('ridge_grid', [])
    if grid:
        inner_train, inner_validation = train_test_split(np.arange(len(x)), test_size=.2, random_state=seed)
        for alpha in grid:
            trial = dict(recipe, ridge=float(alpha), ridge_grid=[])
            errors = []
            for target in targets:
                _, pred, detail = _shape_target(trial, x[inner_train], y[inner_train], x[inner_validation], target)
                errors.append(np.abs(pred - y[inner_validation, target]).sum() / y[inner_validation, target].sum())
                inner_fits += 1
                inner_solves += detail['linear_solve_count']
            inner_records.append({'ridge': float(alpha), 'normalized_raw_mae': float(np.mean(errors))})
        selected['ridge'] = min(inner_records, key=lambda z: z['normalized_raw_mae'])['ridge']
    pred, train_pred = np.empty((len(xe), 2)), np.empty_like(y)
    teacher_fits = 0
    if targets == [1]:
        teacher = _teacher_v16(x, y, np.concatenate([x, xe]), ALL_FEATURES)
        train_pred[:], pred[:] = teacher[:len(x)], teacher[len(x):]
        teacher_fits = 2
    target_meta = {}
    for target in targets:
        train_pred[:, target], pred[:, target], target_meta[str(target)] = _shape_target(selected, x, y, xe, target)
    return pred, {'train_predictions': train_pred, 'target_details': target_meta,
        'selected_ridge': float(selected.get('ridge', 10)), 'inner_selection': inner_records,
        'inner_selection_rows': int(round(len(x) * .2)) if grid else 0,
        'fit_count': len(targets) + inner_fits + teacher_fits,
        'linear_solve_count': inner_solves + sum(v['linear_solve_count'] for v in target_meta.values()),
        'teacher_component_fit_count': teacher_fits,
        'teacher_kind': 'v16_components' if teacher_fits else None,
        'train_prediction_semantics': 'final full-training fitted model, optimistically in-sample'}


def _kernel(recipe, x, y, xe, seed):
    folds = int(recipe.get('oof_folds', 3))
    oof = np.full_like(y, np.nan)
    fold_trace = []
    for train, valid in KFold(folds, shuffle=True, random_state=seed).split(x):
        oof[valid] = _teacher_v16(x[train], y[train], x[valid], ALL_FEATURES)
        fold_trace.append({'train_rows': len(train), 'validation_rows': len(valid),
                           'validation_indices': valid.tolist()})
    if not np.isfinite(oof).all():
        raise RuntimeError('Incomplete teacher OOF predictions')
    teacher = _teacher_v16(x, y, np.concatenate([x, xe]), ALL_FEATURES)
    teacher_train, teacher_eval = teacher[:len(x)], teacher[len(x):]
    loss_scale = np.maximum(y.mean(axis=0), 1e-8)
    residual = (y - oof) / loss_scale
    indices = [1] if recipe.get('target_scope', 'both') == 'time' else [0, 1]
    feature_subset = TIME_COLUMNS if indices == [1] else list(dict.fromkeys(IRON_COLUMNS + TIME_COLUMNS))
    feature_indices = [ALL_FEATURES.index(n) for n in feature_subset]
    scaler = StandardScaler().fit(x[:, feature_indices])
    a, b = scaler.transform(x[:, feature_indices]), scaler.transform(xe[:, feature_indices])
    components = min(int(recipe.get('components', 4)), a.shape[1], len(a) - 1)
    if recipe.get('projection', 'pca') == 'pls':
        projection = PLSRegression(n_components=components, scale=False, max_iter=500).fit(a, residual[:, indices])
    else:
        projection = PCA(n_components=components, svd_solver='full').fit(a)
    a, b = projection.transform(a), projection.transform(b)
    projected_scale = StandardScaler().fit(a)
    a, b = projected_scale.transform(a), projected_scale.transform(b)
    rank = min(int(recipe.get('rank', 96)), len(a))
    gamma = float(recipe.get('gamma', .3))
    if recipe.get('kernel', 'rff') == 'nystrom':
        basis = Nystroem(kernel='rbf', gamma=gamma, n_components=rank, random_state=seed, n_jobs=1)
    else:
        basis = RBFSampler(gamma=gamma, n_components=rank, random_state=seed)
    a, b = basis.fit_transform(a), basis.transform(b)
    model = RobustRidge(float(recipe.get('ridge', 10)), recipe.get('loss', 'mae'),
                        int(recipe.get('irls_steps', 6))).fit(a, residual[:, indices])
    correction_train, correction_eval = np.zeros_like(y), np.zeros((len(xe), 2))
    correction_train[:, indices] = model.predict(a) * loss_scale[indices]
    correction_eval[:, indices] = model.predict(b) * loss_scale[indices]
    return teacher_eval + correction_eval, {
        'train_predictions': teacher_train + correction_train,
        'teacher_eval_predictions': teacher_eval, 'teacher_train_predictions': teacher_train,
        'teacher_oof_predictions': oof, 'crossfit_teacher_corrected_train_predictions': oof + correction_train,
        'train_prediction_semantics': 'full fitted teacher plus residual model; optimistic in-sample',
        'residual_training_semantics': 'training residuals use teacher OOF; residual model itself is fitted in-sample',
        'teacher_kind': 'v16_components', 'teacher_component_fit_count': 2 * (folds + 1),
        'fit_count': 2 * (folds + 1) + 2, 'linear_solve_count': model.linear_solve_count,
        'teacher_fold_trace': fold_trace, 'teacher_oof_sha256': hashlib.sha256(oof.tobytes()).hexdigest(),
        'feature_subset': feature_subset, 'projection': recipe.get('projection', 'pca'),
        'actual_components': components, 'actual_rank': rank,
        'normalized_residual_train_mae_curve': model.trace,
        'objective': 'smoothed_normalized_raw_residual_MAE' if recipe.get('loss', 'mae') == 'mae' else 'normalized_raw_residual_MSE',
        'inner_selection': [], 'selected_ridge': float(recipe.get('ridge', 10))}


def fit_predict(recipe, X_train, y_train, X_eval, seed=260927, feature_names=None):
    """Return positive [Iron, Time] predictions; outer validation labels are absent.

    Meta arrays are diagnostics for the caller to save separately before JSON.
    Neither family applies a champion blend or output extrapolation multiplier.
    """
    start = time.perf_counter()
    _validate_recipe(recipe)
    if isinstance(seed, bool) or not isinstance(seed, Integral):
        raise ValueError('seed must be an integer')
    x, y, xe = [np.asarray(value, dtype=np.float64) for value in (X_train, y_train, X_eval)]
    if feature_names is None or list(feature_names) != ALL_FEATURES:
        raise ValueError('Exact historical ALL_FEATURES names/order required')
    if x.ndim != 2 or xe.ndim != 2 or x.shape[1] != len(ALL_FEATURES) or xe.shape[1] != x.shape[1] or y.shape != (len(x), 2):
        raise ValueError('Expected matching Nx22 features and Nx2 targets')
    if len(x) < 20 or len(xe) < 1 or not all(np.isfinite(v).all() for v in (x, y, xe)) or (y <= 0).any():
        raise ValueError('Requires >=20 finite training rows and positive target values')
    family = recipe.get('family')
    if family not in FAMILIES or recipe.get('target_scope', 'both') not in ('time', 'both'):
        raise ValueError('Unsupported family or target_scope')
    if recipe.get('loss', 'mae') not in ('mae', 'mse') or float(recipe.get('ridge', 10)) <= 0:
        raise ValueError('Loss must be mae/mse and ridge positive')
    if not 1 <= int(recipe.get('irls_steps', 6)) <= 30:
        raise ValueError('irls_steps outside [1,30]')
    if family == 'shape_additive':
        if recipe.get('target', 'raw') not in ('raw', 'log') or not 3 <= int(recipe.get('knots', 5)) <= 12 or not 3 <= int(recipe.get('pair_knots', 4)) <= 8:
            raise ValueError('Invalid shape target or spline size')
        if float(recipe.get('pair_penalty', 20)) <= 0 or float(recipe.get('roughness', 1)) < 0:
            raise ValueError('Invalid shape penalty')
        grid = recipe.get('ridge_grid', [])
        if len(grid) > 5 or any(float(a) <= 0 for a in grid):
            raise ValueError('ridge_grid requires <=5 positive values')
    else:
        if recipe.get('target', 'raw') != 'raw' or recipe.get('ridge_grid'):
            raise ValueError('Residual model uses raw targets and fixed predeclared ridge')
        if recipe.get('kernel', 'rff') not in ('rff', 'nystrom') or recipe.get('projection', 'pca') not in ('pca', 'pls'):
            raise ValueError('Unsupported kernel/projection')
        if not 2 <= int(recipe.get('oof_folds', 3)) <= 5 or not 1 <= int(recipe.get('components', 4)) <= 12:
            raise ValueError('Invalid OOF folds/components')
        if not 8 <= int(recipe.get('rank', 96)) <= 512 or not 0 < float(recipe.get('gamma', .3)) <= 10:
            raise ValueError('Invalid kernel rank/gamma')
    with threadpool_limits(limits=1):
        pred, meta = _shape(recipe, x, y, xe, int(seed)) if family == 'shape_additive' else _kernel(recipe, x, y, xe, int(seed))
    if not np.isfinite(pred).all():
        raise RuntimeError('Nonfinite structural predictions')
    meta['positivity_clip_count'] = int((pred <= 0).sum())
    pred = np.maximum(pred, 1e-8)
    meta.update({'family': family, 'seed': int(seed), 'elapsed_seconds': time.perf_counter() - start,
                 'evaluation_label_access': False, 'n_train': len(x), 'n_eval': len(xe),
                 'recipe': dict(recipe)})
    return pred, meta

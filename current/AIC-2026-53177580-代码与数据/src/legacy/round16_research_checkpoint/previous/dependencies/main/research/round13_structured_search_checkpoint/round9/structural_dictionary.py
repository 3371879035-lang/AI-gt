"""Fold-local, original-output-scale functions for joint sparse LAD selection.

The dictionary is fitted from X and an already fitted Round8Regressor; it never
reads labels.  Its output is Phi, not a prediction:

    prediction = supplied_baseline_prediction + Phi @ coefficients

All columns except ``additive_level`` are the supplied prediction multiplied by
a centered nonlinear function. Thus LAD on the original y optimizes the actual
absolute error, even though the reference curves were learned in log space.
The finite dictionary, not arbitrary nonlinear curves, defines the MILP domain.
"""

from itertools import combinations

import numpy as np
from scipy.special import erf


NUMERIC_FEATURES = [
    'air_volume', 'cold_air_press', 'hot_air_press', 'oxygen', 'hot_air_temp',
    'coal_rate', 'humidity', 'gas_rate', 'furnace_top_press', 'upper_press_diff',
    'lower_press_diff', 'total_press_diff', 'air_press_ratio',
    'furnace_top_temp_avg', 'air_speed', 'furnace_throat_temp', 'pig',
    'all_quality', 'consumption', 'fuel_rate', 'coke_rate',
]


def _function(q, kind):
    if kind == 'tanh':
        return np.tanh(q)
    if kind == 'erf':
        return erf(q)
    if kind == 'atan':
        return np.arctan(q)
    if kind == 'relu':
        return np.maximum(q, 0.0)
    if kind == 'softplus':
        return np.logaddexp(0.0, q)
    if kind == 'smoothrelu':
        return 0.5 * (q + np.sqrt(1.0 + q * q))
    if kind == 'sin':
        return np.sin(q)
    if kind == 'damped_sin':
        return np.sin(q) / (1.0 + 0.1 * q * q)
    if kind == 'linear':
        return q
    raise ValueError(kind)


class StructuralDictionary:
    """A compact function library with alternatives, gates, and interactions.

    ``names``, ``groups``, and ``family`` align with the returned columns.
    Non-None entries in ``groups`` denote mutually exclusive *alternative*
    functions. Amplitudes, interactions, and all other columns are independent.
    ``exclusive_groups`` maps each alternative group to its column indices.
    Neither column screening nor response normalization occurs in this class.
    """

    def fit(self, X, baseline_model, target=0):
        self.target = int(target)
        reference = baseline_model.base.base
        selected = [('time', reference.time_scale)]
        if self.target == 0:
            selected.insert(0, ('iron', reference.iron_center))

        self.shape_specs = []
        self.core_labels = []
        self.core_kinds = []
        for label, model in selected:
            n = len(model.features)
            columns = list(model.features)
            if label == 'time':
                columns += ['coal_rate', 'all_quality']
            self.shape_specs.append({
                'label': label,
                'features': columns,
                'n': n,
                'mean': np.array(model.mean, copy=True),
                'std': np.array(model.std, copy=True),
                'p': np.array(model.p, copy=True),
                'kinds': list(model.kinds),
                'pair_kind': model.pair if label == 'time' else None,
            })
            self.core_labels.extend(f'{label}:{name}' for name in model.features)
            self.core_kinds.extend(model.kinds)
            if label == 'time':
                self.core_labels.append('time:coal_rate*all_quality')
                self.core_kinds.append(model.pair)

        raw = X[NUMERIC_FEATURES].to_numpy(dtype=float)
        self.raw_mean = raw.mean(axis=0)
        self.raw_std = np.maximum(raw.std(axis=0), 1e-12)
        self.spout_mean = float((X.spout_no.to_numpy() == 2).mean())
        _, base_functions = self._core(X)
        self.core_mean = base_functions.mean(axis=0)

        self.recipes, self.names, self.groups, self.family = [], [], [], []
        self._add(('level',), 'multiplicative_level', None, 'level')
        self._add(('additive',), 'additive_level', None, 'level')
        self._add(('spout',), 'spout_effect', None, 'category')

        for j, (label, kind) in enumerate(zip(self.core_labels, self.core_kinds)):
            self._add(('amplitude', j), f'{label}:amplitude', None, 'main_amplitude')
            group = f'replace:{label}'
            for shift in (-0.35, 0.35):
                self._add(('shift', j, shift), f'{label}:shift_{shift:+.2f}',
                          group, 'main_shape')
            for log_scale in (-0.30, 0.30):
                self._add(('scale', j, log_scale), f'{label}:logscale_{log_scale:+.2f}',
                          group, 'main_shape')
            if kind in ('relu', 'softplus'):
                alternatives = ['smoothrelu', 'softplus' if kind == 'relu' else 'relu', 'linear']
            elif kind == 'sin':
                alternatives = ['damped_sin', 'tanh', 'linear']
            else:
                alternatives = [k for k in ('tanh', 'erf', 'atan', 'linear') if k != kind][:3]
            for other in alternatives:
                self._add(('alternative', j, other), f'{label}:alternative_{other}',
                          group, 'main_shape')
            self._add(('square', j), f'{label}:self_interaction', None, 'main_curvature')
            self._add(('gate', j), f'{label}:spout_interaction', None, 'category_interaction')

        for i, j in combinations(range(len(self.core_labels)), 2):
            self._add(('interaction', i, j),
                      f'{self.core_labels[i]} X {self.core_labels[j]}',
                      None, 'nonlinear_interaction')

        for j, name in enumerate(NUMERIC_FEATURES):
            self._add(('raw', j), f'raw:{name}:linear', None, 'raw_main')
            self._add(('raw_square', j), f'raw:{name}:quadratic', None, 'raw_main')

        train_functions = self._raw_functions(X)
        self.function_means = train_functions.mean(axis=0)
        self.function_means[:2] = 0.0
        self.exclusive_groups = {}
        for j, group in enumerate(self.groups):
            if group is not None:
                self.exclusive_groups.setdefault(group, []).append(j)
        return self

    def _add(self, recipe, name, group, family):
        self.recipes.append(recipe)
        self.names.append(name)
        self.groups.append(group)
        self.family.append(family)

    def _core(self, X):
        arguments, functions = [], []
        for shape in self.shape_specs:
            z = (X[shape['features']].to_numpy(dtype=float) - shape['mean']) / shape['std']
            p, n = shape['p'], shape['n']
            for j, kind in enumerate(shape['kinds']):
                q = np.exp(p[2 * j + 1]) * (z[:, j] - p[2 * j])
                arguments.append(q)
                functions.append(_function(q, kind))
            if shape['label'] == 'time':
                k, c1, c2, d = p[2 * n:]
                q = np.exp(k) * (z[:, n] - c1) * (z[:, n + 1] - c2) + d
                arguments.append(q)
                functions.append(_function(q, shape['pair_kind']))
        return np.column_stack(arguments), np.column_stack(functions)

    def _raw_functions(self, X):
        arguments, functions = self._core(X)
        centered = functions - self.core_mean
        raw = (X[NUMERIC_FEATURES].to_numpy(dtype=float) - self.raw_mean) / self.raw_std
        spout = (X.spout_no.to_numpy() == 2).astype(float) - self.spout_mean
        columns = []
        for recipe in self.recipes:
            kind = recipe[0]
            if kind in ('level', 'additive'):
                value = np.ones(len(X))
            elif kind == 'spout':
                value = spout
            else:
                j = recipe[1]
                if kind == 'amplitude':
                    value = centered[:, j]
                elif kind == 'shift':
                    value = _function(arguments[:, j] + recipe[2], self.core_kinds[j]) - functions[:, j]
                elif kind == 'scale':
                    value = _function(arguments[:, j] * np.exp(recipe[2]), self.core_kinds[j]) - functions[:, j]
                elif kind == 'alternative':
                    value = _function(arguments[:, j], recipe[2]) - functions[:, j]
                elif kind == 'square':
                    value = centered[:, j] ** 2
                elif kind == 'gate':
                    value = centered[:, j] * spout
                elif kind == 'interaction':
                    value = centered[:, j] * centered[:, recipe[2]]
                elif kind == 'raw':
                    value = raw[:, j]
                elif kind == 'raw_square':
                    value = raw[:, j] ** 2
                else:
                    raise ValueError(kind)
            columns.append(value)
        return np.column_stack(columns)

    def transform(self, X, baseline_predictions):
        baseline = np.asarray(baseline_predictions, dtype=float)
        baseline = baseline[:, self.target] if baseline.ndim == 2 else baseline
        functions = self._raw_functions(X) - self.function_means
        result = functions * baseline[:, None]
        result[:, 1] = 1.0
        return result

    def metadata(self):
        return [{
            'name': name, 'group': group, 'family': family,
        } for name, group, family in zip(self.names, self.groups, self.family)]

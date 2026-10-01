"""Train-only orthogonal functions and LAD residual learning; no query fitting."""
from pathlib import Path
import warnings
import joblib
import numpy as np
from scipy import sparse
from scipy.optimize import linprog, OptimizeWarning
from sklearn.preprocessing import SplineTransformer


class OrthogonalResidual:
    def __init__(self, config, names):
        self.config = dict(config)
        self.names = list(names)

    def raw(self, x, parent):
        x = np.asarray(x, float)
        return np.column_stack([x, np.log(np.maximum(parent, 1e-8)), parent[:, 0] / parent[:, 1]])

    def main(self, x, parent):
        values = (self.raw(x, parent) - self.location) / self.scale
        return np.column_stack([np.ones(len(x)), self.spline.transform(np.clip(values, -8, 8))])

    def interactions(self, x, parent):
        values = (self.raw(x, parent) - self.location) / self.scale
        pairs = [('air_volume', 'oxygen'), ('coal_rate', 'oxygen'), ('pig', 'consumption'),
                 ('fuel_rate', 'coke_rate'), ('hot_air_temp', 'humidity')]
        cols = [(self.names.index(a), self.names.index(b)) for a, b in pairs
                if a in self.names and b in self.names]
        return np.column_stack([values[:, a] * values[:, b] for a, b in cols]) if cols else np.empty((len(x), 0))

    def design(self, x, parent):
        main = self.main(x, parent)
        if not self.config.get('interactions', False):
            return main
        cross = self.interactions(x, parent)
        return np.column_stack([main, cross - main @ self.projection])

    def fit_basis(self, x, parent):
        raw = self.raw(x, parent)
        self.location = np.median(raw, axis=0)
        self.scale = np.maximum(np.quantile(raw, .75, axis=0) - np.quantile(raw, .25, axis=0), 1e-6)
        self.spline = SplineTransformer(n_knots=4, degree=2, knots='quantile', include_bias=False)
        self.spline.fit(np.clip((raw - self.location) / self.scale, -8, 8))
        main = self.main(x, parent)
        self.projection = np.linalg.lstsq(main, self.interactions(x, parent), rcond=1e-8)[0]
        return self.design(x, parent)

    def fit(self, x, y, parent, regularization, callback):
        callback()
        design = self.fit_basis(x, parent)
        n, width = design.shape
        residual = y[:, 1] - parent[:, 1]
        unit = max(float(np.mean(y[:, 1])), 1e-8)
        design = sparse.csr_matrix(design)
        eye = sparse.eye(n, format='csr')
        lhs = sparse.vstack([sparse.hstack([design, -design, -eye]),
                             sparse.hstack([-design, design, -eye])], format='csr')
        cost = np.r_[np.full(2 * width, regularization), np.full(n, 1 / n)]
        cost[0] = cost[width] = 0  # Unpenalized train-fitted intercept.
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=OptimizeWarning, message='Unrecognized options detected')
            result = linprog(cost, A_ub=lhs, b_ub=np.r_[residual / unit, -residual / unit],
                             bounds=(0, None), method='highs', options={'threads': 1, 'time_limit': 40})
        callback()
        if not result.success:
            raise RuntimeError('LAD solver did not finish: ' + str(result.status))
        self.coefficients = (result.x[:width] - result.x[width:2 * width]) * unit
        self.regularization = regularization
        self.mixture = 1.0
        self.clip = [max(float(y[:, 1].min()) * .5, 1e-3), float(y[:, 1].max()) * 1.5]
        return self

    def predict(self, x, parent):
        result = np.array(parent, dtype=float, copy=True)
        if self.mixture:
            correction = self.design(x, parent) @ self.coefficients
            result[:, 1] = np.clip(parent[:, 1] + self.mixture * correction, *self.clip)
        return result

    def save(self, path):
        joblib.dump({'schema': 'orthogonal_residual_v1', 'state': self.__dict__}, Path(path))

    @classmethod
    def load(cls, path):
        payload = joblib.load(Path(path))
        if payload.get('schema') != 'orthogonal_residual_v1':
            raise ValueError('Unknown residual model schema')
        model = cls.__new__(cls)
        model.__dict__.update(payload['state'])
        return model


def fit_predict(config, x, y, parent, qx, qparent, names, seed,
                selection_y=None, selected_settings=None, callback=lambda: None,
                model_class=OrthogonalResidual):
    del seed
    curves = []
    if selected_settings is None:
        if selection_y is None:
            raise ValueError('Internal selection labels are required; never pass outer labels here')
        best = float(np.mean(abs(qparent[:, 1] - selection_y[:, 1])))
        fixed = {'epochs': 0, 'regularization': .001, 'mixture': 0.0}
        # One structural model with internal selection, not separate worlds.
        for penalty in (.001, .01):
            model = model_class(config, names).fit(x, y, parent, penalty, callback)
            for mixture in (.5, 1.0):
                model.mixture = mixture
                score = float(np.mean(abs(model.predict(qx, qparent)[:, 1] - selection_y[:, 1])))
                curves.append({'phase': 'internal_selection', 'regularization': penalty,
                               'mixture': mixture, 'internal_time_mae': score})
                if score < best:
                    best = score
                    fixed = {'epochs': 1, 'regularization': penalty, 'mixture': mixture}
    else:
        if selection_y is not None:
            raise ValueError('Frozen outer refit must not receive query labels')
        fixed = dict(selected_settings)
    model = model_class(config, names)
    if fixed['epochs']:
        model.fit(x, y, parent, fixed['regularization'], callback)
        model.mixture = fixed['mixture']
    else:
        model.mixture = 0.0
    return {'model': model, 'prediction': model.predict(qx, qparent),
            'train_prediction': model.predict(x, parent), 'selected_settings': fixed,
            'selected_iterations': fixed['epochs'], 'curves': curves}

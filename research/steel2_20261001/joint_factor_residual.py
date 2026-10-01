"""Learn shared OOF residual factors with the actual two-target LAD objective.

Directions are fitted from training-only covariance, never query labels. The
rank-one model shares a correction function; rank-two adds the contrast mode.
Both use the exact parent origin, without teacher-function compression.
"""
import warnings
import numpy as np
from scipy import sparse
from scipy.optimize import linprog, OptimizeWarning
from kernel_residual import KernelResidual


class JointFactorResidual(KernelResidual):
    def fit(self, x, y, parent, regularization, callback):
        callback()
        basis = self.fit_basis(x, parent)
        residual = y / parent - 1
        covariance = np.cov(residual.T)
        eigenvalues, directions = np.linalg.eigh(covariance)
        directions = directions[:, np.argsort(eigenvalues)[::-1][:self.config['rank']]]
        for col in range(directions.shape[1]):
            if directions[0, col] < 0: directions[:, col] *= -1
            directions[:, col] /= np.max(np.abs(directions[:, col]))
        self.directions = directions
        self.training_residual_covariance = covariance
        self.training_mean_y = y.mean(0)
        matrices = [np.hstack([basis * directions[j, k] * (parent[:, j] / self.training_mean_y[j])[:, None]
                              for k in range(directions.shape[1])]) for j in range(2)]
        design = sparse.csr_matrix(np.vstack(matrices))
        target = ((y-parent)/self.training_mean_y).T.reshape(-1)
        n, width = design.shape
        eye = sparse.eye(n, format='csr')
        constraints = sparse.vstack([sparse.hstack([design, -design, -eye]),
                                     sparse.hstack([-design, design, -eye])], format='csr')
        costs = np.r_[np.full(2*width, regularization), np.full(n, 1/n)]
        for k in range(directions.shape[1]):
            costs[k*basis.shape[1]] = costs[width+k*basis.shape[1]] = 0
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=OptimizeWarning, message='Unrecognized options detected')
            result = linprog(costs, A_ub=constraints, b_ub=np.r_[target, -target],
                             bounds=(0, None), method='highs', options={'threads': 1, 'time_limit': 60})
        callback()
        if not result.success: raise RuntimeError('Joint factor LAD did not finish: ' + str(result.status))
        self.coefficients = (result.x[:width]-result.x[width:2*width]).reshape(directions.shape[1], basis.shape[1]).T
        self.regularization = regularization; self.mixture = 1.
        self.clip = [y.min(0)*.25, y.max(0)*4.]
        return self

    def predict(self, x, parent):
        if not self.mixture: return np.asarray(parent, float).copy()
        factors = self.design(x, parent) @ self.coefficients
        fractional_correction = factors @ self.directions.T
        return np.clip(parent * (1+self.mixture*fractional_correction), *self.clip)


def fit_predict(config, x, y, parent, qx, qparent, names, seed,
                selection_y=None, selected_settings=None, callback=lambda: None):
    config = {**config, '_seed': seed, 'nominal_experts': False}
    curves = []
    def objective(pred, truth):
        return float(np.mean(np.abs(pred-truth).sum(0)/np.abs(truth).sum(0)))
    if selected_settings is None:
        if selection_y is None: raise ValueError('Internal selection observations required')
        best = objective(qparent, selection_y)
        fixed = {'epochs': 0, 'regularization': .001, 'mixture': 0., 'rank': config['rank']}
        for penalty in (.001, .01):
            model = JointFactorResidual(config, names).fit(x, y, parent, penalty, callback)
            for mix in (.5, 1.):
                model.mixture = mix
                value = objective(model.predict(qx, qparent), selection_y)
                curves.append({'phase': 'internal_selection', 'regularization': penalty,
                               'mixture': mix, 'joint_wmape_mean': value})
                if value < best:
                    best = value; fixed.update(epochs=1, regularization=penalty, mixture=mix)
    else:
        if selection_y is not None: raise ValueError('Outer query labels prohibited')
        fixed = dict(selected_settings)
        if fixed.get('rank') != config['rank']: raise ValueError('Frozen rank mismatch')
    model = JointFactorResidual(config, names)
    if fixed['epochs']:
        model.fit(x, y, parent, fixed['regularization'], callback); model.mixture = fixed['mixture']
    else: model.mixture = 0.
    return {'model': model, 'prediction': model.predict(qx, qparent), 'train_prediction': model.predict(x, parent),
            'selected_settings': fixed, 'selected_iterations': fixed['epochs'], 'curves': curves}

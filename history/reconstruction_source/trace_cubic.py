"""Cubic response pursuit with explicit weak nuisance projection, fitted on labels."""
from copy import deepcopy
import numpy as np
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
from rebuilt_modules import CubicPursuit

_training_context = None


def first_trace_trial(config, recorded):
    global _training_context
    from runtime import ROOT, X, Y
    import joblib
    if _training_context is None:
        m = joblib.load(ROOT.parent/'round17_retrained_cubic_stopping/model/model.joblib')
        _training_context = m, np.log(Y[:, 1]/m.base.predict(X)[:, 1])
    m, target = _training_context
    fit = TraceCubicPursuit(**config).fit(X, target, m.time, m.base.base.iron, stages=1)
    diagnostics = fit.diagnostics[0]
    return dict(configuration=config, **diagnostics,
                difference_from_record=float(diagnostics['training_direction_objective']-recorded))


_prediction_context = None


def full_trace_trial(config):
    global _training_context, _prediction_context
    from runtime import ROOT, X, Y, XT
    import joblib
    import pandas as pd
    if _training_context is None:
        m = joblib.load(ROOT.parent/'round17_retrained_cubic_stopping/model/model.joblib')
        _training_context = m, np.log(Y[:, 1]/m.base.predict(X)[:, 1])
    m, target = _training_context
    cubic = TraceCubicPursuit(**config).fit(X, target, m.time, m.base.base.iron)
    if _prediction_context is None:
        prefix = m.base.predict(XT)[:, 1]*np.exp(1.5*m.components(XT)[0])
        gold = pd.read_csv(ROOT/'reference_c17.csv').iloc[:, 2].to_numpy()
        _prediction_context = prefix, gold
    prefix, gold = _prediction_context
    delta = prefix*np.exp(-.5*cubic.predict(XT))-gold
    return dict(configuration=config, mean=float(np.abs(delta).mean()),
                maximum=float(np.abs(delta).max()), rms=float(np.sqrt(np.mean(delta*delta))),
                diagnostics=cubic.diagnostics), cubic


class TraceCubicPursuit(CubicPursuit):
    def __init__(self, projection_alpha=.01, penalize_intercept=True, start_layout='rows',
                 parameterization='unit', gradient_formula='projected', optimizer_memory=10,
                 numerical_step=None, **kwargs):
        super().__init__(**kwargs)
        self.projection_alpha = projection_alpha
        self.penalize_intercept = penalize_intercept
        self.start_layout = start_layout
        self.parameterization, self.gradient_formula = parameterization, gradient_formula
        self.optimizer_memory = optimizer_memory
        self.numerical_step = numerical_step

    def choose_fit(self, fits, stage):
        return min(fits, key=lambda value:value.fun)

    def draw_starts(self, rng, z, residual, stage, all_starts):
        if self.rng_schedule != 'sequential':
            constructor = np.random.RandomState if self.legacy_rng else np.random.default_rng
            if self.rng_schedule == 'stage':
                rng = constructor(self.seed+stage)
            elif self.rng_schedule == 'stage100':
                rng = constructor(self.seed+100*stage)
            else:
                raise ValueError(self.rng_schedule)
        if self.start_layout == 'rows':
            shape = (3, z.shape[1])
            starts = rng.normal(size=shape) if self.initial_distribution == 'normal' else rng.uniform(-1,1,size=shape)
        elif self.start_layout == 'columns':
            shape = (z.shape[1], 3)
            starts = (rng.normal(size=shape) if self.initial_distribution == 'normal' else rng.uniform(-1,1,size=shape)).T
        elif self.start_layout == 'all_columns':
            starts = all_starts[stage]
        else:
            raise ValueError(self.start_layout)
        return starts*self.initial_scale

    def fit(self, x, residual, time, iron, stages=3):
        self.time, self.iron = deepcopy(time), deepcopy(iron)
        self.scaler = StandardScaler().fit(self.raw(x))
        z = self.coordinates(x); lower = np.c_[np.ones(len(x)), z]
        penalty = self.projection_alpha*np.eye(lower.shape[1])
        if not self.penalize_intercept:
            penalty[0, 0] = 0
        inverse = np.linalg.solve(lower.T@lower+penalty, lower.T)
        target = np.asarray(residual)-np.mean(residual); r = target.copy()
        rng = np.random.RandomState(self.seed) if self.legacy_rng else np.random.default_rng(self.seed)
        all_starts = None
        if self.start_layout == 'all_columns':
            shape = (z.shape[1], 9)
            draws = rng.normal(size=shape) if self.initial_distribution == 'normal' else rng.uniform(-1,1,size=shape)
            all_starts = draws.T.reshape(3,3,z.shape[1])
        shared_starts = self.draw_starts(rng, z, target, 0, all_starts) if self.reuse_starts else None
        self.components, self.diagnostics, self.start_diagnostics, columns = [], [], [], []
        for stage in range(stages):
            energy = r@r
            self._stage_energy = energy
            def objective(v):
                norm = np.linalg.norm(v)
                u = v if self.parameterization == 'raw' else v/norm
                t = z@u
                g = t**3; g -= lower@(inverse@g)
                num, den = r@g, g@g
                value = -num*num/(den*energy)
                if self.jacobian != 'analytic':
                    return value if self.normalize_objective else value*energy
                jac = 3*t[:, None]**2*z
                if self.gradient_formula == 'projected':
                    jac -= lower@(inverse@jac)
                    base = jac.T@r-num/den*(jac.T@g)
                elif self.gradient_formula == 'orthogonal_formula':
                    rp = r-lower@(inverse@r)
                    base = jac.T@rp-num/den*(jac.T@g)
                else:
                    raise ValueError(self.gradient_formula)
                grad = -2*num/den*base/energy
                if self.parameterization == 'unit':
                    gradient = (grad-u*(u@grad))/norm
                elif self.parameterization == 'unit_tangent':
                    gradient = grad-u*(u@grad)
                else:
                    gradient = grad
                return (value, gradient) if self.normalize_objective else (value*energy, gradient*energy)
            starts = shared_starts if self.reuse_starts else self.draw_starts(rng, z, r, stage, all_starts)
            if self.normalize_starts:
                starts /= np.linalg.norm(starts, axis=1)[:, None]
            options = dict(maxiter=self.maxiter[stage] if isinstance(self.maxiter, list) else self.maxiter,
                           gtol=self.gtol[stage] if isinstance(self.gtol, list) else self.gtol)
            if self.method == 'L-BFGS-B':
                options['ftol'] = self.ftol[stage] if isinstance(self.ftol, list) else self.ftol
                options['maxcor'] = self.optimizer_memory
            if self.jacobian != 'analytic' and self.numerical_step is not None:
                options['eps' if self.jacobian is None else 'finite_diff_rel_step'] = self.numerical_step
            fits = [minimize(objective, initial, jac=True if self.jacobian == 'analytic' else self.jacobian,
                             method=self.method, options=options) for initial in starts]
            self.start_diagnostics.append([dict(objective=float(f.fun if self.normalize_objective else f.fun/energy), iterations=int(f.nit), success=bool(f.success)) for f in fits])
            fit = self.choose_fit(fits, stage)
            u = fit.x/np.linalg.norm(fit.x); raw = (z@u)**3; projection = inverse@raw
            column = raw-lower@projection; scale = column.std(); column /= scale
            self.components.append((u, projection, scale)); columns.append(column)
            self.diagnostics.append(dict(stage=stage, training_direction_objective=float(fit.fun if self.normalize_objective else fit.fun/energy),
                                         iterations=int(fit.nit), success=bool(fit.success)))
            a = np.column_stack(columns)
            co = np.linalg.solve(a.T@a+self.direction_alpha*np.eye(len(columns)), a.T@target)
            r = target-a@co
        self.coef = np.linalg.solve(a.T@a+3000*np.eye(stages), a.T@target)
        return self

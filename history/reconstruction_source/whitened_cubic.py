"""Restore the R16 response-coordinate whitening before cubic pursuit."""
from copy import deepcopy
import numpy as np
from sklearn.preprocessing import StandardScaler
from trace_cubic import TraceCubicPursuit


class WhitenedCubicPursuit(TraceCubicPursuit):
    def __init__(self, rotation_mode='symmetric', covariance_mode='raw_n', **kwargs):
        super().__init__(**kwargs)
        self.rotation_mode = rotation_mode
        self.covariance_mode = covariance_mode

    def coordinates(self, x):
        z = np.clip(self.scaler.transform(self.raw(x)), -3, 3)
        return z@self.rotation

    def fit(self, x, residual, time, iron, stages=3):
        self.time, self.iron = deepcopy(time), deepcopy(iron)
        self.scaler = StandardScaler().fit(self.raw(x))
        z = np.clip(self.scaler.transform(self.raw(x)), -3, 3)
        if self.covariance_mode == 'raw_n':
            covariance = z.T@z/len(z)
        elif self.covariance_mode == 'centered_n':
            covariance = np.cov(z, rowvar=False, bias=True)
        elif self.covariance_mode == 'centered_n_minus_1':
            covariance = np.cov(z, rowvar=False)
        elif self.covariance_mode == 'unclipped_n_minus_1':
            covariance = np.cov(self.scaler.transform(self.raw(x)), rowvar=False)
        else:
            raise ValueError(self.covariance_mode)
        values, vectors = np.linalg.eigh(covariance)
        principal = vectors/np.sqrt(.2+.8*np.maximum(values, 0))
        if self.rotation_mode == 'symmetric':
            self.rotation = principal@vectors.T
        elif self.rotation_mode == 'principal':
            self.rotation = principal
        elif self.rotation_mode == 'principal_descending':
            self.rotation = principal[:, ::-1]
        elif self.rotation_mode == 'cholesky':
            factor = np.linalg.cholesky(.2*np.eye(len(values))+.8*covariance)
            self.rotation = np.linalg.solve(factor.T, np.eye(len(values)))
        else:
            raise ValueError(self.rotation_mode)
        return super().fit(x, residual, time, iron, stages=stages)


_context = None
_prediction_context = None


def whitened_trial(config, first_only=False):
    global _context, _prediction_context
    from runtime import ROOT, X, Y, XT
    import json
    import joblib
    import pandas as pd
    if _context is None:
        m = joblib.load(ROOT.parent/'round17_retrained_cubic_stopping/model/model.joblib')
        target = np.log(Y[:, 1]/m.base.predict(X)[:, 1])
        recorded = json.loads((ROOT/'overnight_20261102/user_records/round17_reproduction_manifest.json').read_text('utf-8'))['first_training']['pursuit_optimizer_diagnostics']
        _context = m, target, recorded
    m, target, recorded = _context
    cubic = WhitenedCubicPursuit(**config).fit(X, target, m.time, m.base.base.iron, stages=1 if first_only else 3)
    errors = [float(d['training_direction_objective']-recorded[j]['training_direction_objective']) for j, d in enumerate(cubic.diagnostics)]
    row = dict(configuration=config, diagnostics=cubic.diagnostics, training_trace_errors=errors)
    if first_only:
        row['first_start_diagnostics'] = [dict(d, trace_error=float(d['objective']-recorded[0]['training_direction_objective']))
                                          for d in cubic.start_diagnostics[0]]
        return row, None
    if _prediction_context is None:
        prefix = m.base.predict(XT)[:, 1]*np.exp(1.5*m.components(XT)[0])
        gold = pd.read_csv(ROOT/'reference_c17.csv').iloc[:, 2].to_numpy()
        _prediction_context = prefix, gold
    prefix, gold = _prediction_context
    delta = prefix*np.exp(-.5*cubic.predict(XT))-gold
    row.update(mean=float(np.abs(delta).mean()), maximum=float(np.abs(delta).max()), rms=float(np.sqrt(np.mean(delta*delta))))
    return row, cubic


def native_seed_trace_trial(seed, layout, normalize_objective=True, gtol=1e-6, ftol=1e-9, start_layout='rows'):
    config = dict(seed=seed, layout=layout, projection_alpha=.01, penalize_intercept=True,
                  direction_alpha=1000., ftol=ftol, gtol=gtol, normalize_objective=normalize_objective,
                  start_layout=start_layout)
    first, _ = whitened_trial(config, first_only=True)
    d = first['diagnostics'][0]
    if d['iterations'] == 17 and d['success'] and abs(first['training_trace_errors'][0]) < 3e-10:
        return whitened_trial(config)
    return first, None

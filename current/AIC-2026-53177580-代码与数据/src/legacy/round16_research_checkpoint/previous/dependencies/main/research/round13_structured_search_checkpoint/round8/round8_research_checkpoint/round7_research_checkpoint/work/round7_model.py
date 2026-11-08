"""Frozen round-seven research model. Fit never accesses validation/test labels.

Mixture weights were selected on reused development OOF predictions, not an
independent holdout. See round7_config.json for the model-selection scope.
"""
from pathlib import Path
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
PRE = ROOT.parent / 'previous' / 'round6_research_checkpoint'
for directory in (PRE/'round5_research_checkpoint'/'baseline',
                  PRE/'round5_research_checkpoint', PRE/'research'):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
from baseline_model import FEATURES
from round6_model import Round6Regressor
from flexible_shape import FlexibleShape
from harmonic_model import HarmonicCorrection


def selected_parts(model, X):
    """Predict existing components; no labels or dataset loading occurs here."""
    r5 = model.base
    r4 = r5.round4
    r3 = r4.base_
    main = r3.main_
    parts = {
        'r6': model.predict(X), 'r5': r5.predict(X),
        'r2': r3.previous_.predict(X),
        'pure_corrected': main.predict(X), 'pure_raw': main.base.predict(X),
        'gate': r4.gate_.predict(X),
    }
    time_models = {'t0': model.reference_time, 't4': r4.time_,
                   't_scale': model.time_scale}
    for name, component in time_models.items():
        value = component.predict(X)
        p = parts['r6'].copy()
        p[:, 0] *= np.exp(.38*(value-np.log(p[:, 1])))
        p[:, 1] = np.exp(value)
        parts[name] = p
    p = parts['r6'].copy()
    p[:, 0] = np.exp(r5.iron_models[1].predict(X)+.38*np.log(p[:, 1]))
    parts['iron_lin'] = p
    value = model.link_center + np.log1p(
        model.link_power*model.iron_link.predict(X))/model.link_power
    p = parts['r6'].copy()
    p[:, 0] = np.exp(value+.38*np.log(p[:, 1]))
    parts['iron_link'] = p
    return parts


class Round7Regressor:
    def __init__(self, config=None):
        self.config = (json.loads((ROOT/'round7_config.json').read_text())
                       if config is None else dict(config))

    def fit(self, X, y):
        X = X[FEATURES]
        y = np.asarray(y, dtype=float)
        self.base = Round6Regressor().fit(X, y)
        self.skew = FlexibleShape(**self.config['skew_config']).fit(
            X, np.log(y[:, 1]), self.base.time_scale)
        residual = np.log(y/self.base.predict(X))
        self.harmonic = HarmonicCorrection(
            alpha=self.config['harmonic_alpha']).fit(X, residual)
        return self

    def predict(self, X):
        X = X[FEATURES]
        parts = selected_parts(self.base, X)
        anchor = parts['r6']
        difference = np.zeros_like(anchor)
        for name, weight in self.config['component_weights'].items():
            difference += (parts[name]-anchor)*np.asarray(weight)
        p = anchor + self.config['lp_step']*difference
        time_delta = self.skew.predict(X)-self.base.time_scale.predict(X)
        delta = self.config['skew_step']*np.column_stack(
            [.38*time_delta, time_delta])
        delta += self.config['harmonic_step']*self.harmonic.predict(X)
        return p*np.exp(delta)

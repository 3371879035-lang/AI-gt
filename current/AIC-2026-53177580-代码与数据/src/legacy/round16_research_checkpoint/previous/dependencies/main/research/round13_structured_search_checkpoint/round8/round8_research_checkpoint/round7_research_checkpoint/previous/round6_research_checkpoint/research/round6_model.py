"""Frozen round-six research candidate; no identifier enters any predictor.

The coefficients were chosen using repeated development five-fold CV.
This candidate has NOT reached the requested 96.5 repeated-CV threshold.
"""
from pathlib import Path
import sys
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
PRE = ROOT.parent / 'round5_research_checkpoint'
for directory in (PRE, PRE / 'baseline'):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
from baseline_model import FEATURES
from round5_model import Round5Regressor
from round6_shapes import Shape6, ScalePriorShape, QuantizedShape


class Round6Regressor:
    def __init__(self, config=None):
        self.config = (json.loads((ROOT / 'round6_config.json').read_text())
                       if config is None else dict(config))

    def fit(self, X, y):
        X = X[FEATURES]
        y = np.asarray(y, dtype=float)
        self.base = Round5Regressor().fit(X, y)
        self.reference_time = self.base.round4.base_.main_.base.tm
        self.reference_iron = self.base.iron_models[0]
        time = np.log(y[:, 1])
        iron_ratio = np.log(y[:, 0]) - 0.38 * time
        self.time_scale = ScalePriorShape(
            target='time', step=0.2, strength=3, metric='std'
        ).fit(X, time, initial=self.reference_time)
        self.time_amplitude = QuantizedShape(
            target='time', step=0.02, strength=100
        ).fit(X, time, initial=self.reference_time)
        self.iron_center = Shape6(
            target='iron', center_reg=30.
        ).fit(X, iron_ratio, initial=self.reference_iron)
        self.link_power = 0.2
        self.link_center = float(iron_ratio.mean())
        transformed_ratio = np.expm1(
            self.link_power * (iron_ratio - self.link_center)
        ) / self.link_power
        self.iron_link = Shape6(
            target='iron', weight=-2 * self.link_power
        ).fit(X, transformed_ratio, initial=self.reference_iron,
              weights=np.exp(iron_ratio - self.link_center))
        return self

    def predict_components(self, X):
        X = X[FEATURES]
        anchor = self.base.predict(X)
        t0 = self.reference_time.predict(X)
        i0 = self.reference_iron.predict(X)
        delta_scale = self.time_scale.predict(X) - t0
        delta_amplitude = self.time_amplitude.predict(X) - t0
        delta_center = self.iron_center.predict(X) - i0
        link_value = self.iron_link.predict(X)
        link_log = self.link_center + np.log1p(
            np.maximum(self.link_power * link_value, -0.99)
        ) / self.link_power
        return anchor, delta_scale, delta_amplitude, delta_center, link_log - i0

    def predict(self, X):
        anchor, ds, da, dc, dl = self.predict_components(X)
        c = self.config
        dt = c['scale_step'] * ds + c['amplitude_step'] * da
        di = c['iron_center_step'] * dc + c['iron_link_step'] * dl
        return anchor * np.exp(np.column_stack([di + 0.38 * dt, dt]))

"""Frozen round-three model: symbolic curves, sparse correction and an ensemble."""
import json
from pathlib import Path

from baseline_model import FEATURES
from median_model import SplitMedianCoupled
from previous_model import PreviousRegressor
from sparse_model import CorrectedRegressor


class Round3Regressor:
    def __init__(self):
        path = Path(__file__).resolve().parent / 'round3_config.json'
        self.config = json.loads(path.read_text(encoding='utf-8'))

    def fit(self, X, y):
        X = X[FEATURES]
        self.previous_ = PreviousRegressor().fit(X, y)
        self.main_ = CorrectedRegressor(
            base=SplitMedianCoupled(**self.config['main_config']),
            **self.config['correction'],
        ).fit(X, y)
        return self

    def predict(self, X):
        X = X[FEATURES]
        return (
            self.config['main_weight'] * self.main_.predict(X)
            + self.config['previous_weight'] * self.previous_.predict(X)
        )

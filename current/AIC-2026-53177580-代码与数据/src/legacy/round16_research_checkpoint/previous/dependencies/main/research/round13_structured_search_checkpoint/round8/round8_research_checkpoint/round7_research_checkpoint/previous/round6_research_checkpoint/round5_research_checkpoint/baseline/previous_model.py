"""Round 2: frozen equal-weight ensemble, no external data or online service."""
from pathlib import Path
import json
import numpy as np
from baseline_model import SmoothEnsembleRegressor, FEATURES
from adaptive_gam import AdaptiveCoupled

class PreviousRegressor:
    def __init__(self):
        self.config=json.loads((Path(__file__).resolve().parent/'round2_config.json').read_text(encoding='utf-8'))
    def fit(self,X,y):
        self.base_=SmoothEnsembleRegressor(self.config['component_configs']).fit(X,y)
        self.adaptive_=AdaptiveCoupled(**self.config['adaptive']).fit(X,y)
        return self
    def predict(self,X):
        return self.config['baseline_weight']*self.base_.predict(X)+self.config['adaptive_weight']*self.adaptive_.predict(X)

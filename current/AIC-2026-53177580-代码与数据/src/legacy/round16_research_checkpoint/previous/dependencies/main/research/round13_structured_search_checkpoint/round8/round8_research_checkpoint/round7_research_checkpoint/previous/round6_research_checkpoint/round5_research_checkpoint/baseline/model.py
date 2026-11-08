"""Two round-four candidates, preserving the scored round-three baseline."""
import json
from pathlib import Path
import numpy as np
from baseline_model import FEATURES
from gate_model import GatedRegressor
from time_shape import TimeShape


class SemifinalRegressor:
    def __init__(self):
        self.config=json.loads((Path(__file__).resolve().parent/'config.json').read_text())

    def fit(self,X,y):
        X=X[FEATURES];y=np.asarray(y)
        self.gate_=GatedRegressor(**self.config['gate']).fit(X,y)
        self.base_=self.gate_.base_
        self.time_=TimeShape(**self.config['time_model']).fit(X,np.log(y[:,1]))
        return self

    def predict(self,X,candidate='a'):
        X=X[FEATURES];cfg=self.config['candidates'][candidate]
        baseline=self.base_.predict(X)
        p=baseline.copy()
        weight=cfg['iron_gate_weight']
        if weight:
            gated=self.gate_.predict(X)
            p[:,0]=(1-weight)*p[:,0]+weight*gated[:,0]
        weight=cfg['new_time_weight']
        p[:,1]=weight*np.exp(self.time_.predict(X))+(1-weight)*self.base_.previous_.predict(X)[:,1]
        if cfg['update_step']!=1.0:
            p=baseline+cfg['update_step']*(p-baseline)
        return p

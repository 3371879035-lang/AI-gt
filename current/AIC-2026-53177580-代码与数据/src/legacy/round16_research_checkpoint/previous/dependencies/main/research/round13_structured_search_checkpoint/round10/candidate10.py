"""Retained research candidate: R8 plus the small latent-regime correction.

Selected after round-ten repeated development comparisons. This candidate has
not reached 96.5 locally and has no new official leaderboard score.
"""
from env10 import *
from structural_latent import LatentRegimeCorrection
import argparse,json,hashlib,joblib,io,numpy as np,pandas as pd
from threadpoolctl import threadpool_limits


class LatentOnlyRegressor:
    def __init__(self,step=.25):self.step=float(step)
    def fit(self,X,y,base=None,inner_offset=None):
        X=X[FEATURES];y=np.asarray(y)
        self.base=Round8Regressor().fit(X,y) if base is None else base
        if inner_offset is None:
            inner_offset=np.zeros_like(y)
            for tr,va in fold_indices(3,20261031,len(y)):
                inner_offset[va]=Round8Regressor().fit(X.iloc[tr],y[tr]).predict(X.iloc[va])
        self.correction=LatentRegimeCorrection(components=8,dimension=8,coordinate='raw',covariance='diag',local='main',loss='lad',penalty=10.).fit(X,y,self.base,offset=inner_offset)
        return self
    def predict(self,X):
        X=X[FEATURES];base=self.base.predict(X)
        return base+self.step*self.correction.predict_delta(X,base)




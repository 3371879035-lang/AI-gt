from __future__ import annotations
import numpy as np
from v16_model import IMQJointBasis

CONFIG={
    'research_component':'M8ac03478719f',
    'n_bags':32,'fraction':0.8,'bootstrap':True,
    'aggregation':'geometric_log_mean','seed':891,
    'latent_c':0.35,'blend':0.5
}

class BaggedJointIMQ:
    def __init__(self,n_bags=32,fraction=.8,bootstrap=True,seed=891):
        self.n_bags=int(n_bags);self.fraction=float(fraction);self.bootstrap=bool(bootstrap);self.seed=int(seed)
    def fit(self,D,y):
        y=np.asarray(y,float);rng=np.random.default_rng(self.seed)
        self.base=IMQJointBasis().fit(D,y)
        self.bags=[];self.training_row_ids=[]
        size=int(round(len(D)*self.fraction))
        for _ in range(self.n_bags):
            idx=rng.choice(len(D),size=size,replace=self.bootstrap)
            self.bags.append(IMQJointBasis().fit(D.iloc[idx],y[idx]))
            self.training_row_ids.append(idx.astype(int))
        return self
    def predict(self,D):
        q=np.stack([m.predict(D) for m in self.bags],axis=0)
        return q.mean(axis=0)

def fit_bagged(D):
    y=np.c_[np.log(D.tap_iron.to_numpy(float)),np.log(D.tap_time_len.to_numpy(float))]
    X=D.drop(columns=['sample_id','tap_iron','tap_time_len'])
    return BaggedJointIMQ().fit(X,y)

def apply_v17(v16,D,bagged):
    q=bagged.predict(D);raw=np.exp(q)
    latent=raw[:,0]*(v16[:,1]/raw[:,1])**CONFIG['latent_c']
    out=v16.copy();w=CONFIG['blend'];out[:,0]=(1-w)*v16[:,0]+w*latent
    if not np.isfinite(out).all() or (out<=0).any():raise ValueError('invalid V17')
    return out

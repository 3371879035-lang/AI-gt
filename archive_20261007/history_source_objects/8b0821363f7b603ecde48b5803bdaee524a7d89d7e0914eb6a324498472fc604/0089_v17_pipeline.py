from __future__ import annotations
import numpy as np
from v16_pipeline import IMQJointBasis, fit_pipeline, predict_pipeline

V17_CONFIG = {
    'research_component': 'M8ac03478719f',
    'family': 'bagged_joint_imq',
    'n_bags': 32,
    'fraction': 0.8,
    'bootstrap': True,
    'aggregation': 'geometric_log_mean',
    'seed': 891,
    'latent_c': 0.35,
    'blend': 0.5,
}

class BaggedJointIMQ:
    """32 row-bootstrap V15-style joint IMQ models; geometric aggregation in output space."""
    def __init__(self,n_bags=32,fraction=.8,bootstrap=True,seed=891):
        self.n_bags=int(n_bags);self.fraction=float(fraction);self.bootstrap=bool(bootstrap);self.seed=int(seed)
    def fit(self,D,y_joint_log):
        y=np.asarray(y_joint_log,float)
        if len(D)!=len(y):raise ValueError('row mismatch')
        rng=np.random.default_rng(self.seed)
        # The historical research component also fitted a full-data IMQ base before the bags.
        # It does not enter prediction, but is retained to preserve the exact recipe/audit trail.
        self.base=IMQJointBasis().fit(D,y)
        self.bags=[]; self.training_row_ids=[]
        size=int(round(len(D)*self.fraction))
        for _ in range(self.n_bags):
            idx=rng.choice(len(D),size=size,replace=self.bootstrap)
            self.bags.append(IMQJointBasis().fit(D.iloc[idx],y[idx]))
            self.training_row_ids.append(idx.astype(int))
        return self
    def predict_log(self,D):
        q=np.stack([m.predict(D) for m in self.bags],axis=0)
        return q.mean(axis=0)


def fit_v17(D):
    v16=fit_pipeline(D)
    y=np.c_[np.log(D.tap_iron.to_numpy(float)),np.log(D.tap_time_len.to_numpy(float))]
    X=D.drop(columns=['sample_id','tap_iron','tap_time_len'])
    bag=BaggedJointIMQ().fit(X,y)
    return {
        'version':'V17_bagged_joint_latent_96.4662',
        'v16':v16,
        'bagged':bag,
        'config':V17_CONFIG,
    }


def predict_v17(bundle,D,return_intermediates=False):
    v16=predict_pipeline(bundle['v16'],D)
    q=bundle['bagged'].predict_log(D)
    raw=np.exp(q)
    c=float(bundle['config']['latent_c']);w=float(bundle['config']['blend'])
    latent=raw[:,0]*(v16[:,1]/raw[:,1])**c
    out=v16.copy();out[:,0]=(1-w)*v16[:,0]+w*latent
    if not np.isfinite(out).all() or (out<=0).any():raise ValueError('invalid V17 prediction')
    if return_intermediates:return {'V16':v16,'bagged_raw':raw,'V17':out}
    return out

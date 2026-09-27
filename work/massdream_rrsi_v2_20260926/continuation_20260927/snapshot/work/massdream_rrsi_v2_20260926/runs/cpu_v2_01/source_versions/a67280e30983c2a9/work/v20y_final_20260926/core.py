"""Fold-local, reproducible predictors. No competition test labels are read."""
from __future__ import annotations
import os
for _k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[_k]='1'
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

SEEDS=[42,137,271]
IC=['air_volume','oxygen','pig','total_press_diff','consumption','fuel_rate','furnace_throat_temp','hot_air_temp','all_quality','lower_press_diff','coal_rate','air_press_ratio']
TC=['total_press_diff','furnace_throat_temp','hot_air_temp','coal_rate','all_quality','air_press_ratio','spout_no']
UC=list(dict.fromkeys(IC+TC))
ALL_FEATURES=['air_volume','cold_air_press','hot_air_press','oxygen','hot_air_temp','coal_rate','humidity','gas_rate','furnace_top_press','upper_press_diff','lower_press_diff','total_press_diff','air_press_ratio','furnace_top_temp_avg','air_speed','furnace_throat_temp','pig','all_quality','consumption','fuel_rate','coke_rate','spout_no']
DIRECT=dict(depth=4,iterations=1100,learning_rate=.035,l2_leaf_reg=6,loss_function='RMSE')
RES3=dict(depth=3,iterations=1400,learning_rate=.03,l2_leaf_reg=12,loss_function='RMSE')
RES2=dict(depth=2,iterations=1800,learning_rate=.025,l2_leaf_reg=20,loss_function='RMSE')
RES1=dict(depth=1,iterations=2400,learning_rate=.02,l2_leaf_reg=30,loss_function='RMSE')

def sha256(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def merge_data(samples, features):
    if not samples.sample_id.is_unique or not features.sample_id.is_unique:
        raise ValueError('duplicate sample IDs')
    if set(samples.sample_id)!=set(features.sample_id): raise ValueError('sample/feature ID sets differ')
    out=samples.merge(features,on='sample_id',how='left',sort=False,validate='one_to_one')
    if out.sample_id.tolist()!=samples.sample_id.tolist():raise ValueError('order changed')
    return out

def read_train(d):
    d=Path(d);out=merge_data(pd.read_csv(d/'train_samples.csv'),pd.read_csv(d/'train_features.csv'))
    a=out[ALL_FEATURES+['tap_iron','tap_time_len']].to_numpy(float)
    if not np.isfinite(a).all() or not (a[:,-2:]>0).all():raise ValueError('nonfinite data/nonpositive targets')
    return out

def read_test(d):
    d=Path(d);out=merge_data(pd.read_csv(d/'test_samples.csv'),pd.read_csv(d/'test_features.csv'))
    if not np.isfinite(out[ALL_FEATURES].to_numpy(float)).all():raise ValueError('nonfinite test features')
    return out

def metrics(y, pred):
    y=np.asarray(y,float);pred=np.asarray(pred,float)
    if y.shape!=pred.shape or y.ndim!=2 or y.shape[1]!=2:raise ValueError('shape must be n x 2')
    if not np.isfinite(y).all() or not np.isfinite(pred).all():raise ValueError('nonfinite y/pred')
    denom=np.abs(y).sum(axis=0)
    if (denom<=0).any():raise ValueError('zero denominator')
    w=np.abs(y-pred).sum(axis=0)/denom
    return dict(wmape_iron=float(w[0]),wmape_time=float(w[1]),score=float(100-50*w.sum()),n=len(y))

def make_folds(n,k,seed):
    return [(tr,va) for tr,va in KFold(k,shuffle=True,random_state=seed).split(np.arange(n))]

def crossfit(X,y,factory,n_splits=3,seed=903):
    pred=None;trace=[]
    for tr,va in make_folds(len(X),n_splits,seed):
        model=factory().fit(X[tr],y[tr]);pv=np.asarray(model.predict(X[va]))
        if pv.ndim==1:pv=pv[:,None]
        if pred is None:pred=np.full((len(X),pv.shape[1]),np.nan)
        pred[va]=pv;trace.append({'train':tr.tolist(),'validation':va.tolist()})
    if pred is None or not np.isfinite(pred).all():raise ValueError('incomplete crossfit')
    return pred,trace

def reconstruct_latent(z,time,c=.35,a=0.,center=0.):
    l=np.log(np.asarray(time,float))-center
    return np.exp(np.asarray(z)+c*l+a*l*l)

class SplineMain:
    def __init__(self, mode='post',knots=5,alpha=1.,pair=None,pair_knots=6,pair_alpha=100.,clip_q=0.):
        self.mode=mode;self.knots=knots;self.alpha=alpha;self.pair=pair
        self.pair_knots=pair_knots;self.pair_alpha=pair_alpha;self.clip_q=clip_q
    def fit(self,X,y):
        X=np.asarray(X,float);self.lo=np.quantile(X,self.clip_q,axis=0);self.hi=np.quantile(X,1-self.clip_q,axis=0)
        X=np.clip(X,self.lo,self.hi) if self.clip_q else X
        spline=SplineTransformer(n_knots=self.knots,degree=3,include_bias=False)
        if self.mode=='pre':self.base=make_pipeline(StandardScaler(),spline,Ridge(alpha=self.alpha))
        else:self.base=make_pipeline(spline,StandardScaler(),Ridge(alpha=self.alpha))
        self.base.fit(X,y);bt=self.base.predict(X)
        if self.pair is not None:
            self.sp=SplineTransformer(n_knots=self.pair_knots,degree=3,include_bias=False,knots='quantile')
            P=self.sp.fit_transform(X[:,self.pair]);Z=self._tensor(P)
            self.psc=StandardScaler().fit(Z);self.pm=Ridge(alpha=self.pair_alpha).fit(self.psc.transform(Z),y-bt)
        return self
    @staticmethod
    def _tensor(P):
        k=P.shape[1]//2
        return (P[:,:k,None]*P[:,None,k:]).reshape(len(P),-1)
    def predict(self,X):
        X=np.asarray(X,float);X=np.clip(X,self.lo,self.hi) if self.clip_q else X
        pred=self.base.predict(X)
        if self.pair is not None:
            pred=pred+self.pm.predict(self.psc.transform(self._tensor(self.sp.transform(X[:,self.pair]))))
        return pred

class CatEnsemble:
    def __init__(self,params=None,seeds=SEEDS):self.params=dict(params or DIRECT);self.seeds=list(seeds)
    def fit(self,X,y):
        self.models=[]
        for seed in self.seeds:
            model=CatBoostRegressor(**self.params,random_seed=seed,thread_count=1,verbose=False,allow_writing_files=False)
            model.fit(X,y);self.models.append(model)
        return self
    def logpreds(self,X):return np.array([m.predict(X,thread_count=1) for m in self.models])
    def predict(self,X):return self.logpreds(X).mean(axis=0)
    def expmean(self,X,offset=0.):return np.exp(self.logpreds(X)+offset).mean(axis=0)

class Anchor:
    """Complete V7A ancestry retrained *inside* a fold; history adds V2/V4/V5 comparisons."""
    def __init__(self,seeds=SEEDS,historical=False):self.seeds=list(seeds);self.historical=historical
    def _family(self,D,cols,y,main,resparams,direct=None):
        X=D[cols].to_numpy(float);main.fit(X,y)
        c=direct or CatEnsemble(DIRECT,self.seeds).fit(X,y)
        r=CatEnsemble(resparams,self.seeds).fit(X,y-main.predict(X))
        return (cols,main,c,r)
    def fit(self,D):
        yi=np.log(D.tap_iron.to_numpy(float));yt=np.log(D.tap_time_len.to_numpy(float))
        self.full=self._family(D,ALL_FEATURES,yi,SplineMain(mode='pre'),RES3)
        self.iron=self._family(D,IC,yi,SplineMain(mode='pre'),RES3)
        tp=[TC.index('coal_rate'),TC.index('all_quality')]
        self.time=self._family(D,TC,yt,SplineMain(pair=tp),RES2)
        self.latent=CatEnsemble(DIRECT,self.seeds).fit(D[UC].to_numpy(float),yi-.35*yt)
        if self.historical:
            self.v2time=self._family(D,TC,yt,SplineMain(mode='pre'),RES3,self.time[2])
            self.v4iron=self._family(D,IC,yi,SplineMain(pair=[IC.index('all_quality'),IC.index('coal_rate')],pair_knots=4,pair_alpha=30.),RES1,self.iron[2])
            self.v5time=self._family(D,TC,yt,SplineMain(pair=tp,clip_q=.02),RES2,self.time[2])
        return self
    @staticmethod
    def _predict_family(fam,D):
        cols,main,c,r=fam;X=D[cols].to_numpy(float)
        return c.expmean(X),r.expmean(X,main.predict(X))
    def predict_all(self,D):
        fd,fr=self._predict_family(self.full,D);v1=.65*fr+.35*fd
        id,ir=self._predict_family(self.iron,D);v3i=.7*(.9*ir+.1*id)+.3*v1
        td,tr=self._predict_family(self.time,D);v3t=.7*tr+.3*td
        lat=reconstruct_latent(self.latent.predict(D[UC].to_numpy(float)),v3t)
        out={'V3':np.c_[v3i,v3t], 'V6':np.c_[.75*v3i+.25*lat,v3t],'V7A':np.c_[.5*v3i+.5*lat,v3t]}
        if self.historical:
            cd,cr=self._predict_family(self.v2time,D);out['V2']=np.c_[v3i,.7*cr+.3*cd]
            cd,cr=self._predict_family(self.v4iron,D);out['V4']=np.c_[.7*(.7*cr+.3*cd)+.3*v1,v3t]
            cd,cr=self._predict_family(self.v5time,D);out['V5']=np.c_[v3i,.7*cr+.3*cd]
        return out
    def predict(self,D):return self.predict_all(D)['V7A']

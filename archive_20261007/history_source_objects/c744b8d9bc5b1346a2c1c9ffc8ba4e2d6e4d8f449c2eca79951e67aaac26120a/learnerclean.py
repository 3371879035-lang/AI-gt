"""B5PC: small-data predictive-error reconciliation, not a full PCN reproduction.

Only train inputs estimate conditional feature predictability. That predictability
is NOT a calibrated probability that a sensor or label is correct. Test inference
changes per-sample latent values, never model parameters or source CSV values.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

FEATURES='air_volume cold_air_press hot_air_press oxygen hot_air_temp coal_rate humidity gas_rate furnace_top_press upper_press_diff lower_press_diff total_press_diff air_press_ratio furnace_top_temp_avg air_speed furnace_throat_temp pig all_quality consumption fuel_rate coke_rate'.split()
TARGETS=['tap_iron','tap_time_len']
OUTPUTS=['sample_id','pred_tap_iron','pred_tap_time_len']


def metrics(y, pred):
    y=np.asarray(y,dtype=np.float64);p=np.asarray(pred,dtype=np.float64)
    if y.ndim!=2 or y.shape[1]!=2 or p.shape!=y.shape or len(y)==0:
        raise ValueError('Expected nonempty (n,2) labels and predictions')
    if not np.isfinite(y).all() or not np.isfinite(p).all() or (y<=0).any():
        raise ValueError('Invalid labels/predictions')
    ae=np.abs(p-y);w=ae.sum(0)/y.sum(0)
    return dict(n=len(y),wmape_iron=float(w[0]),wmape_time=float(w[1]),
                score=max(0.,100-50*float(w.sum())),
                mae_iron=float(ae[:,0].mean()),mae_time=float(ae[:,1].mean()))


def join_tables(samples, features, labelled):
    s=samples.copy(deep=True);f=features.copy(deep=True)
    expected={'sample_id','spout_no'}|(set(TARGETS) if labelled else set())
    if set(s.columns)!=expected or 'sample_id' not in f.columns:
        raise ValueError('Sample schema invalid')
    if set(f.columns)&(set(TARGETS)|{'spout_no'}):
        raise ValueError('Label/category leakage in feature table')
    for d in [s,f]:
        if d.sample_id.isna().any() or d.sample_id.duplicated().any():
            raise ValueError('Missing/duplicate IDs')
    if set(s.sample_id)!=set(f.sample_id):raise ValueError('ID sets differ')
    d=s.merge(f,on='sample_id',validate='one_to_one',how='left',sort=False)
    if d.sample_id.tolist()!=s.sample_id.tolist():raise ValueError('ID order changed')
    num=[c for c in d if c!='sample_id']
    for c in num:d[c]=pd.to_numeric(d[c],errors='raise')
    if not np.isfinite(d[num].to_numpy(float)).all():raise ValueError('Nonfinite input')
    if not d.spout_no.isin([1,2]).all():raise ValueError('Unexpected spout category')
    if labelled and (d[TARGETS].to_numpy()<=0).any():raise ValueError('Nonpositive label')
    return d


def select_recipe(y, predictions, names=None):
    """Uses only the explicitly passed selection labels; deterministic tie order."""
    names=sorted(predictions) if names is None else sorted(names)
    if not names:raise ValueError('Empty pool')
    y=np.asarray(y,float)
    loss=np.array([np.abs(np.asarray(predictions[n])-y).sum(0)/y.sum(0) for n in names])
    if not np.isfinite(loss).all():raise ValueError('Nonfinite selection loss')
    return [names[int(np.argmin(loss[:,j]))] for j in range(2)]


def robust_scale(x):
    m=np.median(x,axis=0)
    s=np.quantile(x,.75,axis=0)-np.quantile(x,.25,axis=0)
    s=np.where(s>1e-10,s,1.)
    return m,s


class PredictiveReconciler:
    """OOF-calibrated linear conditional network and robust iterative inference.

    E=.5||z-x||² + lam sum_j skill_j Huber((B_j z-b_j)/sigma_j).
    A positive observation prior makes each row objective strictly convex.
    Eight IRLS solves are fixed, with per-row (not batch-adaptive) weights.
    The output gate and trust region keep large corrections optional/bounded.
    """
    def __init__(self, alpha=10., lam=.3, n_steps=8, seed=1,
                 max_move=.5, gate_quantile=.90, n_calibration_folds=3):
        self.alpha=float(alpha);self.lam=float(lam);self.n_steps=int(n_steps)
        self.seed=int(seed);self.max_move=float(max_move);self.gate_quantile=float(gate_quantile)
        self.n_calibration_folds=int(n_calibration_folds)
        if self.alpha<=0 or self.lam<0 or self.n_steps<1 or self.max_move<0:
            raise ValueError('Invalid reconciler settings')

    @staticmethod
    def _check(x):
        x=np.asarray(x,np.float64)
        if x.ndim!=2 or x.shape[1]<2 or len(x)==0 or not np.isfinite(x).all():
            raise ValueError('Expected finite, nonempty feature matrix')
        return x

    def _fit_linear(self,x):
        center,scale=robust_scale(x);u=(x-center)/scale
        d=x.shape[1];W=np.zeros((d,d));b=np.empty(d)
        for j in range(d):
            cols=np.arange(d)!=j
            m=Ridge(alpha=self.alpha,solver='cholesky').fit(u[:,cols],u[:,j])
            W[j,cols]=m.coef_;b[j]=m.intercept_
        return center,scale,W,b

    def fit(self,x):
        x=self._check(x)
        if len(x)<max(12,self.n_calibration_folds*3):raise ValueError('Too few training samples')
        self.n_features_in_=x.shape[1];self.n_train_=len(x)
        self.calibration_folds_=[]
        oof=np.empty_like(x);ref=np.empty_like(x)
        for tr,va in KFold(self.n_calibration_folds,shuffle=True,random_state=self.seed).split(x):
            cen,scale,W,b=self._fit_linear(x[tr])
            oof[va]=(((x[va]-cen)/scale)@W.T+b)*scale+cen
            ref[va]=cen
            self.calibration_folds_.append((tr.copy(),va.copy()))
        self.center_,self.scale_,self.W_,self.b_=self._fit_linear(x)
        denom=np.mean((x-ref)**2,axis=0)
        self.skill_=np.clip(1-np.mean((x-oof)**2,axis=0)/np.maximum(denom,1e-15),0,.995)
        # Calibration sigma is a residual scale, not recovered measurement noise.
        residual=(x-oof)/self.scale_
        self.sigma_=np.maximum(np.median(np.abs(residual),axis=0)/.6744897501960817,.05)
        self.B_=np.eye(self.n_features_in_)-self.W_
        self.oof_residual_=residual
        q=self._quality(residual)
        self.gate_threshold_=float(np.quantile(q,self.gate_quantile))
        self.gate_span_=max(float(np.quantile(q,.99)-self.gate_threshold_),.25)
        return self

    def predict_fields(self,x):
        x=self._check(x)
        if x.shape[1]!=self.n_features_in_:raise ValueError('Feature width changed')
        u=(x-self.center_)/self.scale_
        return (u@self.W_.T+self.b_)*self.scale_+self.center_

    def _quality(self,residual):
        if self.skill_.sum()==0:return np.zeros(len(residual))
        r=np.minimum(np.abs(residual)/self.sigma_,10.)
        return np.sqrt(np.sum(self.skill_*r*r,axis=1)/max(self.skill_.sum(),1e-12))

    def energy(self,z,u):
        r=(z@self.B_.T-self.b_)/self.sigma_
        ar=np.abs(r);h=np.where(ar<=1,.5*r*r,ar-.5)
        return .5*np.sum((z-u)**2,axis=1)+self.lam*np.sum(self.skill_*h,axis=1)

    def transform(self,x,return_trace=False):
        x=self._check(x)
        if x.shape[1]!=self.n_features_in_:raise ValueError('Feature width changed')
        u=(x-self.center_)/self.scale_
        residual=u@self.B_.T-self.b_
        quality=self._quality(residual)
        gate=np.clip((quality-self.gate_threshold_)/self.gate_span_,0,1)
        if self.skill_.sum()==0:gate[:]=0
        z=u.copy();e0=self.energy(z,u);trace=[e0]
        eye=np.eye(self.n_features_in_)
        if self.lam and self.skill_.sum()>0:
            for _ in range(self.n_steps):
                r=(z@self.B_.T-self.b_)/self.sigma_
                weight=self.skill_/self.sigma_**2/np.maximum(1.,np.abs(r))
                A=eye[None]+self.lam*np.einsum('ji,bj,jk->bik',self.B_,weight,self.B_,optimize=True)
                v=u+self.lam*(weight*self.b_)@self.B_
                z=np.linalg.solve(A,v[...,None])[...,0]
                trace.append(self.energy(z,u))
        # Uniform row-wise damping is convex interpolation and preserves energy improvement.
        move=z-u
        trust=np.minimum(1.,self.max_move/np.maximum(np.max(np.abs(move),axis=1),1e-15))
        reconciled=u+trust[:,None]*move
        clean_u=u+gate[:,None]*(reconciled-u)
        clean=clean_u*self.scale_+self.center_
        errors=np.clip(residual/self.sigma_,-10,10)*self.skill_
        info={'clean':clean,'latent':reconciled*self.scale_+self.center_,
              'errors':errors,'quality':quality,'gate':gate,
              'energy_before':e0,'energy_after':self.energy(clean_u,u)}
        if return_trace:info['energy_trace']=np.stack(trace)
        return info

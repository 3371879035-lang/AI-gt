"""Fold-local teacher calibration; a real learner, not a prediction lookup.

The caller supplies OUT-OF-FOLD teacher predictions for correction training and
teacher predictions from the full fitting split for queries. No evaluator label
is accepted by predict(). Raw and log residual objectives are distinguished.
"""
from __future__ import annotations
from collections.abc import Callable
import numpy as np
from sklearn.linear_model import Ridge, QuantileRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

MODES=('identity','bias_lad','affine_lad','context_ridge','context_lad')


def _check(x, teacher, y=None):
    x,t=np.asarray(x,float),np.asarray(teacher,float)
    if x.ndim!=2 or t.shape!=(len(x),2) or not len(x):
        raise ValueError('Expected features NxD and teacher Nx2')
    if not np.isfinite(x).all() or not np.isfinite(t).all() or (t<=0).any():
        raise ValueError('Features finite, teacher finite and positive required')
    if y is not None:
        y=np.asarray(y,float)
        if y.shape!=t.shape or not np.isfinite(y).all() or (y<=0).any():
            raise ValueError('Positive finite labels Nx2 required')
    return x,t,y


class TeacherCorrection:
    def __init__(self,mode='identity',*,coordinate='raw',penalty=0.,target_scope='both'):
        if mode not in MODES or coordinate not in ('raw','log') or target_scope not in ('both','iron','time'):
            raise ValueError('Unsupported calibration recipe')
        if not np.isfinite(penalty) or penalty<0:raise ValueError('penalty must be nonnegative')
        self.mode,self.coordinate,self.penalty,self.target_scope=mode,coordinate,float(penalty),target_scope

    def _design(self,x,t):
        # Features vary by method, never by inference batch statistics.
        a=t if self.coordinate=='raw' else np.log(t)
        return np.column_stack([a,x]) if self.mode.startswith('context') else a

    def fit(self,x,teacher_oof,y):
        x,t,y=_check(x,teacher_oof,y)
        self.width=x.shape[1]
        self.cols={'both':(0,1),'iron':(0,),'time':(1,)}[self.target_scope]
        self.scale=y.mean(axis=0) if self.coordinate=='raw' else np.ones(2)
        r=(y-t)/self.scale if self.coordinate=='raw' else np.log(y/t)
        self.models={}; self.bias=np.zeros(2)
        self.scaler=StandardScaler().fit(self._design(x,t))
        a=self.scaler.transform(self._design(x,t))
        with threadpool_limits(limits=1):
            for j in self.cols:
                if self.mode=='identity':continue
                if self.mode=='bias_lad':self.bias[j]=float(np.median(r[:,j]));continue
                if self.mode=='context_ridge':model=Ridge(alpha=self.penalty)
                else:model=QuantileRegressor(quantile=.5,alpha=self.penalty,solver='highs')
                model.fit(a,r[:,j]);self.models[j]=model
        p=self.predict(x,t)
        self.stats={'train_teacher_wmape':(np.abs(t-y).sum(0)/y.sum(0)).tolist(),
                    'train_corrected_wmape':(np.abs(p-y).sum(0)/y.sum(0)).tolist(),
                    'train_rows':len(x),'objective':('normalized_raw_MAE' if self.coordinate=='raw' else 'absolute_log_residual') if 'lad' in self.mode else 'normalized_residual_L2' if self.mode=='context_ridge' else 'none'}
        return self

    def predict(self,x,teacher):
        x,t,_=_check(x,teacher)
        if x.shape[1]!=self.width:raise ValueError('feature width mismatch')
        p=t.copy()
        if self.mode=='identity':return p
        a=self.scaler.transform(self._design(x,t))
        for j in self.cols:
            r=np.full(len(x),self.bias[j]) if self.mode=='bias_lad' else self.models[j].predict(a)
            p[:,j]=t[:,j]+r*self.scale[j] if self.coordinate=='raw' else t[:,j]*np.exp(r)
        if not np.isfinite(p).all() or (p<=0).any():
            raise FloatingPointError('Calibration made an invalid prediction; no silent clipping')
        return p

    def metadata(self):
        params=0 if self.mode=='identity' else len(self.cols) if self.mode=='bias_lad' else len(self.cols)*(len(self.scaler.mean_)+1)
        return {'mode':self.mode,'coordinate':self.coordinate,'penalty':self.penalty,
                'target_scope':self.target_scope,'correction_parameters':params,
                'feature_mean':self.scaler.mean_.tolist(),'feature_scale':self.scaler.scale_.tolist(),
                'coefficients':{str(k):m.coef_.tolist() for k,m in self.models.items()},
                'intercepts':{str(k):float(m.intercept_) for k,m in self.models.items()},
                'bias':self.bias.tolist(),**self.stats}


def build_teacher_oof(x,y,x_query,train_ids,*,seed:int,predictor:Callable,n_splits=3):
    """Teacher training strictly on subfolds; full-fit query comes last.

    `train_ids` must identify only the CURRENT outer fitting rows. This function
    has no reference to the outer validation labels or global dataset.
    """
    x,y,x_query=np.asarray(x,float),np.asarray(y,float),np.asarray(x_query,float)
    ids=np.asarray(train_ids)
    if len(ids)!=len(x) or len(set(ids.tolist()))!=len(x) or y.shape!=(len(x),2):
        raise ValueError('Unique row IDs and matching data required')
    oof=np.empty_like(y);covered=np.zeros(len(x),int);traces=[]
    for tr,va in KFold(n_splits,shuffle=True,random_state=seed).split(x):
        p=np.asarray(predictor(x[tr],y[tr],x[va]),float)
        if p.shape!=(len(va),2) or not np.isfinite(p).all() or (p<=0).any():
            raise ValueError('Invalid teacher OOF')
        oof[va]=p;covered[va]+=1
        traces.append({'train_ids':ids[tr].tolist(),'valid_ids':ids[va].tolist(),'kind':'inner_oof'})
    if not np.all(covered==1):raise RuntimeError('OOF rows must be covered exactly once')
    q=np.asarray(predictor(x,y,x_query),float)
    if q.shape!=(len(x_query),2) or not np.isfinite(q).all() or (q<=0).any():
        raise ValueError('Invalid teacher query predictions')
    traces.append({'train_ids':ids.tolist(),'valid_ids':[],'query_rows':len(x_query),'kind':'full_fit_query'})
    return oof,q,traces


class HistoricalComponentTeacher:
    """Serializable two-component teacher; not the complete V16 champion."""
    def __init__(self,feature_names):
        self.feature_names=list(feature_names)

    def fit(self,x,y):
        import pandas as pd
        from learners import _history_components
        module,names,self.source_hashes=_history_components()
        if self.feature_names!=names:raise ValueError('Exact historical feature order required')
        d=pd.DataFrame(np.asarray(x,float),columns=names)
        y=np.asarray(y,float)
        with threadpool_limits(limits=1):
            self.joint=module.IMQJointBasis().fit(d,np.log(y))
            self.time=module.PSplineTime().fit(d,np.log(y[:,1]))
        return self

    def predict(self,x):
        import pandas as pd
        d=pd.DataFrame(np.asarray(x,float),columns=self.feature_names)
        with threadpool_limits(limits=1):
            joint=self.joint.predict(d);log_time=self.time.predict_log(d)
        return np.exp(np.c_[joint[:,0]-.35*joint[:,1]+.35*log_time,log_time])

"""Low-capacity common-error specialist helpers.

The specialist only sees the same ten ProductAugmented inputs plus the three
frozen pair products. It predicts a bounded log-Time correction to the mean
of the six Product experts. No outer/test labels are accepted at inference.
"""
from __future__ import annotations
import numpy as np

PRODUCT_FEATURES=(
    "total_press_diff","upper_press_diff","lower_press_diff","furnace_throat_temp",
    "hot_air_temp","coal_rate","all_quality","air_press_ratio","spout_no","coke_rate",
)
PAIR_NAMES=(
    ("coal_rate","all_quality"),
    ("lower_press_diff","coke_rate"),
    ("upper_press_diff","coke_rate"),
)
RIDGE=10.0
ALPHAS=(0.0,0.25,0.5,1.0)

def _raw_design(x,names):
    x=np.asarray(x,float);names=list(names);index={n:i for i,n in enumerate(names)}
    missing=[n for n in PRODUCT_FEATURES if n not in index]
    if missing: raise ValueError("Missing Product features: "+",".join(missing))
    cols=[x[:,index[n]] for n in PRODUCT_FEATURES]
    cols.extend(x[:,index[a]]*x[:,index[b]] for a,b in PAIR_NAMES)
    return np.column_stack(cols)

def _design(x,names,state=None):
    raw=_raw_design(x,names)
    if state is None:
        mean=raw.mean(0);scale=np.maximum(raw.std(0),1e-8)
        state={"mean":mean.tolist(),"scale":scale.tolist(),"features":list(PRODUCT_FEATURES),"pairs":[list(p) for p in PAIR_NAMES]}
    else:
        mean=np.asarray(state["mean"],float);scale=np.asarray(state["scale"],float)
        if mean.shape!=(13,) or scale.shape!=(13,):raise ValueError("Bad design state")
    return (raw-mean)/scale,state

def _ridge_fit(a,target):
    a=np.asarray(a,float);target=np.asarray(target,float)
    z=np.column_stack([np.ones(len(a)),a])
    penalty=np.eye(z.shape[1])*RIDGE;penalty[0,0]=0.0
    return np.linalg.solve(z.T@z+penalty,z.T@target)

def apply_common_error(x,names,components,beta,state):
    c=np.asarray(components,float)
    if c.ndim!=2 or c.shape[1]!=7:raise ValueError("Expected MDV2 plus six Product experts")
    a,_=_design(x,names,state);z=np.column_stack([np.ones(len(a)),a])
    beta=np.asarray(beta,float)
    if beta.shape!=(14,):raise ValueError("Expected 14 specialist parameters")
    correction=np.clip(z@beta,-0.05,0.05)
    base=c[:,1:].mean(1)
    pred=base*np.exp(correction)
    if not np.isfinite(pred).all() or (pred<=0).any():raise ValueError("Invalid specialist prediction")
    return pred,correction

def fit_common_error(x,y,names,components):
    y=np.asarray(y,float);c=np.asarray(components,float)
    if c.ndim!=2 or c.shape!=(len(y),7) or (y<=0).any():raise ValueError("Bad fit arrays")
    base=c[:,1:].mean(1)
    target=np.log(y/base)
    a,state=_design(x,names);beta=_ridge_fit(a,target)
    pred,corr=apply_common_error(x,names,c,beta,state)
    return pred,beta,state,{
        "parameters":14,
        "ridge":RIDGE,
        "correction_mae":float(np.abs(corr).mean()),
        "correction_max_abs":float(np.abs(corr).max()),
        "scope":"ten Product features plus three frozen pair products; bounded log correction",
    }

def _wmape(y,p):
    y=np.asarray(y,float);p=np.asarray(p,float)
    return float(np.abs(y-p).sum()/np.abs(y).sum())

def _alpha(y,candidate,parent):
    y=np.asarray(y,float);candidate=np.asarray(candidate,float);parent=np.asarray(parent,float)
    if y.shape!=candidate.shape or y.shape!=parent.shape:raise ValueError("Alpha shape")
    best_a=0.0;best=_wmape(y,parent)
    for a in ALPHAS[1:]:
        pred=parent+a*(candidate-parent);score=_wmape(y,pred)
        if score<best-1e-12:best_a=float(a);best=score
    return best_a,{"parent_wmape":_wmape(y,parent),"candidate_wmape":best,"unshrunk_wmape":_wmape(y,candidate),"grid":list(ALPHAS)}

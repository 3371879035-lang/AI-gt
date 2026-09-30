"""Training-OOF-only T2 aggregation, with an explicit equal-weight anchor."""
from __future__ import annotations
import numpy as np
from scipy.optimize import linprog
from scipy import sparse

def anchor():return np.array([.5]+[1/12]*6)

def fit_weights(pred,y,*,mode):
    pred=np.asarray(pred,float);y=np.asarray(y,float)
    if pred.shape!=(len(y),7) or not np.isfinite(pred).all() or not np.isfinite(y).all() or (y<=0).any():raise ValueError('Invalid OOF inputs')
    if mode=='seven':X=pred;w0=anchor();radius=.25
    elif mode=='blend':X=np.column_stack([pred[:,0],pred[:,1:].mean(1)]);w0=np.array([.5,.5]);radius=.25
    else:raise ValueError('Unknown aggregation')
    n,k=X.shape;scale=y.mean();X=X/scale;target=y/scale
    I=sparse.eye(n,format='csr');J=sparse.eye(k,format='csr');Z=sparse.csr_matrix((n,k));ZZ=sparse.csr_matrix((k,n))
    # Variables: nonnegative weights, absolute errors, absolute anchor deviations.
    A=sparse.vstack([sparse.hstack([X,-I,Z]),sparse.hstack([-X,-I,Z]),sparse.hstack([J,ZZ,-J]),sparse.hstack([-J,ZZ,-J]),sparse.csr_matrix(np.r_[np.zeros(k+n),np.ones(k)][None])],format='csr')
    b=np.r_[target,-target,w0,-w0,radius]
    cost=np.r_[np.zeros(k),np.ones(n)/n,np.ones(k)*.002]
    eq=sparse.csr_matrix(np.r_[np.ones(k),np.zeros(n+k)][None])
    result=linprog(cost,A_ub=A,b_ub=b,A_eq=eq,b_eq=[1.],bounds=(0,None),method='highs')
    if not result.success:raise RuntimeError('OOF shrinkage LP failed: '+result.message)
    w=result.x[:k];w=np.maximum(w,0);w=w/w.sum()
    full=w if mode=='seven' else np.r_[w[0],np.repeat(w[1]/6,6)]
    return full,dict(success=True,objective=float(result.fun),weights=full.tolist(),anchor_l1=float(np.abs(w-w0).sum()),fitted_rows=n,used_outer_labels=False)

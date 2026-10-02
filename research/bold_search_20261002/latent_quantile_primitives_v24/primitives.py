"""Median normal-exponential algebra, not a trained model or full sampler.

Kozumi/Kobayashi 2009/2011 equations 10-13 at p=.5:
v~Exp(mean sigma), error|v~N(0,8*sigma*v), marginal Laplace(2*sigma).
"""
import numpy as np
from scipy.linalg import cho_solve

def weighted_joint(W,residual,variance,leaf_variance):
    W=np.asarray(W,float);r=np.asarray(residual,float);v=np.asarray(variance,float)
    if W.ndim!=2 or r.shape!=(len(W),) or v.shape!=r.shape or not np.isfinite(W).all() or not np.isfinite(r).all():raise ValueError('Weighted leaf schema')
    if not np.isfinite(v).all() or (v<=0).any() or not np.isfinite(leaf_variance) or leaf_variance<=0:raise ValueError('Positive variances')
    precision=1/v;A=np.eye(W.shape[1])/leaf_variance+W.T@(precision[:,None]*W)
    L=np.linalg.cholesky(A);b=W.T@(precision*r);mu=cho_solve((L,True),b,check_finite=False)
    logdet=np.log(v).sum()+W.shape[1]*np.log(leaf_variance)+2*np.log(np.diag(L)).sum()
    logm=-.5*(len(r)*np.log(2*np.pi)+logdet+np.dot(r*precision,r)-np.dot(b,mu))
    if not np.isfinite(mu).all() or not np.isfinite(logm):raise FloatingPointError('Invalid weighted posterior')
    return mu,L,float(logm)

def latent_draw(residual,sigma,rng):
    r=np.asarray(residual,float)
    if not np.isfinite(r).all() or not np.isfinite(sigma) or sigma<=0:raise ValueError('Finite residual and positive scale')
    out=np.empty_like(r);zero=r==0
    out[zero]=rng.gamma(.5,sigma,size=int(zero.sum()))
    # The reciprocal is inverse Gaussian(mean=sqrt(psi/chi),shape=psi).
    # No arbitrary clipping of the working likelihood's latent weights.
    chi=r[~zero]**2/(8*sigma);psi=2/sigma
    if (chi<=0).any() or not np.isfinite(chi).all():raise FloatingPointError('Nonzero GIG argument underflow/overflow')
    out[~zero]=1/rng.wald(np.sqrt(psi/chi),psi)
    if not np.isfinite(out).all() or (out<=0).any():raise FloatingPointError('Positive GIG latent sample')
    return out

def scale_conditional(residual,v,a0,b0):
    r=np.asarray(residual,float);v=np.asarray(v,float)
    if r.shape!=v.shape or not np.isfinite(r).all() or not np.isfinite(v).all() or (v<=0).any() or a0<=0 or b0<=0:raise ValueError('Scale conditional schema')
    return float(a0+1.5*r.size),float(b0+np.sum(v+r*r/(16*v)))

def laplace_mixture_cdf(value,functions,scales):
    f=np.asarray(functions,float);b=np.asarray(scales,float)
    if f.ndim!=2 or b.shape!=(len(f),) or not np.isfinite(f).all() or not np.isfinite(b).all() or (b<=0).any():raise ValueError('Predictive mixture schema')
    d=np.asarray(value,float)[None]-f
    e=.5*np.exp(-np.abs(d)/b[:,None])
    return np.where(d>=0,1-e,e).mean(0)

def laplace_mixture_median(functions,scales):
    f=np.asarray(functions,float);lo=f.min(0);hi=f.max(0)
    for _ in range(64):
        mid=(lo+hi)/2;left=laplace_mixture_cdf(mid,f,scales)<.5
        lo=np.where(left,mid,lo);hi=np.where(left,hi,mid)
    return (lo+hi)/2

"""Fit-local global Laplace RFM, inspired by the author's xRFM algorithm.

Alternates exact kernel ridge solves and numerical-field gradient outer-product
metrics. This has no tree partition, adaptive bandwidth, pretrained artifact,
predictive coding or claim to implement full xRFM / Dream-RSI.
"""
import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

DEFAULTS=dict(metric='full',link='log',origin='direct',max_iterations=6,ridge=.01)


class FitEncoding:
    def __init__(self,x,names):
        if len(names)!=22 or len(set(names))!=22 or 'spout_no' not in names:
            raise ValueError('Expected official fields including nominal spout')
        self.names=list(names);self.cat_index=names.index('spout_no')
        self.num_indices=[i for i in range(22) if i!=self.cat_index]
        x=np.asarray(x,float)
        self.center=np.nanmedian(np.where(np.isfinite(x),x,np.nan),axis=0)
        self.center=np.where(np.isfinite(self.center),self.center,0.)
        filled=np.where(np.isfinite(x),x,self.center)
        q=np.quantile(filled[:,self.num_indices],[.25,.75],axis=0)
        self.scale=np.maximum(q[1]-q[0],1e-6)
        self.levels=np.unique(filled[:,self.cat_index]).tolist()
    def transform(self,x):
        x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=22:raise ValueError('Expected Nx22 fields')
        filled=np.where(np.isfinite(x),x,self.center)
        z=np.clip((filled[:,self.num_indices]-self.center[self.num_indices])/self.scale,-8,8)
        cat=np.zeros((len(x),len(self.levels)+1),dtype=float)
        lookup={v:i for i,v in enumerate(self.levels)}
        for i,v in enumerate(filled[:,self.cat_index]):cat[i,lookup.get(v,len(self.levels))]=1.
        return np.c_[z,cat]


def distance_squared(q,z,M):
    qm=q@M;zm=z@M
    qnorm=np.sum(qm*q,1)[:,None];znorm=np.sum(zm*z,1)[None,:]
    distance=np.maximum(qnorm+znorm-2*qm@z.T,0.)
    # Dot products can turn an identical support point into a tiny positive
    # distance. Resolve only floating-point cancellation, so the self-kernel
    # derivative uses its declared zero subgradient consistently.
    resolution=64*np.finfo(float).eps*np.maximum(qnorm+znorm,1.)
    return np.where(distance<=resolution,0.,distance)


def kernel(q,z,M,bandwidth):
    if not np.isfinite(bandwidth) or bandwidth<=0:raise ValueError('Positive bandwidth required')
    return np.exp(-np.sqrt(distance_squared(q,z,M))/bandwidth)


def kernel_gradient(q,z,M,bandwidth,coefficient):
    """Analytic derivative of K(q,z)@alpha in encoded continuous coordinates.

    Zero-distance terms use the declared zero subgradient of the Laplace cusp,
    including self kernels. This is not a derivative with respect to raw
    clipped inputs, nor a claim to differentiate nominal category identities.
    """
    distance=np.sqrt(distance_squared(q,z,M));K=np.exp(-distance/bandwidth)
    weights=np.zeros_like(distance)
    np.divide(K*coefficient[None,:],distance,out=weights,where=distance>1e-10)
    return ((weights@z)-weights.sum(1)[:,None]*q)@M/bandwidth


def agop_metric(z,M,bandwidth,coefficient,mode,callback=None):
    if mode not in ('full','diagonal','identity'):raise ValueError('Unknown metric mechanism')
    if mode=='identity':return np.eye(z.shape[1]),dict(metric_updated=False,reason='fixed identity control')
    G=np.zeros((21,21))
    for start in range(0,len(z),128):
        if callback:callback()
        gradients=kernel_gradient(z[start:start+128],z,M,bandwidth,coefficient)[:,:21]
        G+=gradients.T@gradients/len(z)
    G=(G+G.T)/2
    amplitude=float(np.diag(G).max())
    if not np.isfinite(G).all():raise FloatingPointError('Nonfinite AGOP')
    if amplitude<=1e-14:return M.copy(),dict(metric_updated=False,reason='zero numerical-field gradient',agop_max_diagonal=amplitude)
    numeric=G/amplitude
    if mode=='diagonal':numeric=np.diag(np.diag(numeric))
    # G is PSD by construction. Fail on material violations instead of hiding
    # them; only roundoff-negative eigenvalues are projected to zero.
    eigenvalues,U=np.linalg.eigh(numeric)
    if eigenvalues.min() < -1e-8:raise FloatingPointError('AGOP lost PSD')
    if eigenvalues.min()<0:numeric=(U*np.maximum(eigenvalues,0))@U.T
    updated=np.eye(z.shape[1]);updated[:21,:21]=numeric
    return updated,dict(metric_updated=True,agop_max_diagonal=amplitude,
        numerical_metric_eigenvalues=np.maximum(eigenvalues,0).tolist(),
        metric_offdiagonal_frobenius=float(np.linalg.norm(numeric-np.diag(np.diag(numeric)))),
        metric_movement=float(np.linalg.norm(updated-M)),nominal_metric_fixed=True)


def solve_predictor(z,target,M,bandwidth,ridge):
    K=kernel(z,z,M,bandwidth)
    # Exact diagonal is k(x,x)=1 even if dot products round to a tiny distance.
    np.fill_diagonal(K,1.)
    A=K+ridge*np.eye(len(z));factor=cho_factor(A,lower=True,check_finite=True)
    coefficient=cho_solve(factor,target,check_finite=True)
    error=float(np.linalg.norm(A@coefficient-target)/(np.linalg.norm(target)+1e-12))
    if error>1e-7 or not np.isfinite(coefficient).all():raise FloatingPointError('Kernel solve failed residual contract')
    return coefficient,dict(linear_solve_relative_residual=error,ridge_diagonal=ridge)



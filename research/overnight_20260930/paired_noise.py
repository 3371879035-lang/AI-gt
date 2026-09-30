"""Training-only control variate labels from independent OOF parent errors."""
import numpy as np


def denoise_targets(y,parent,target_index=1,enabled=True):
    y=np.asarray(y,float);parent=np.asarray(parent,float)
    if y.shape!=parent.shape or y.ndim!=2 or y.shape[1]!=2 or not np.isfinite(y).all() or (y<=0).any() or not np.isfinite(parent).all() or (parent<=0).any():
        raise ValueError('Positive paired training labels and OOF predictions required')
    j=int(target_index)
    if j not in (0,1):raise ValueError('Target index must be 0 or 1')
    other=1-j;error=np.log(y)-np.log(parent)
    centered=error-error.mean(0);cov=centered.T@centered/len(y)
    beta=float(cov[j,other]/max(cov[other,other],1e-12)) if enabled else 0.
    adjusted=y.copy()
    if enabled:adjusted[:,j]=np.exp(np.log(y[:,j])-beta*centered[:,other])
    return adjusted,{'target_index':j,'other_target':other,'coefficient':beta,
        'other_log_error_center':float(error[:,other].mean()),'log_error_covariance':cov.tolist(),
        'log_error_correlation':float(cov[0,1]/np.sqrt(max(cov[0,0]*cov[1,1],1e-24))),
        'enabled':bool(enabled),'fit_scope':'Current fit labels and independently OOF parent predictions only',
        'query_boundary':'This label transformation is never executed on query rows'}

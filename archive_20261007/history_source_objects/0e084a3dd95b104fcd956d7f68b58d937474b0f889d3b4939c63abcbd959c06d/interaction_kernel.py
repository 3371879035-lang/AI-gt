"""Positive semidefinite, normalized distinct-field interaction kernel."""
import math
import numpy as np
from sklearn.gaussian_process.kernels import Kernel,Hyperparameter

class InteractionKernel(Kernel):
    def __init__(self,length_scale,order_weights,max_order=3,categorical_last=True,
                 length_scale_bounds=(.5,40.),order_weights_bounds=(.001,3.)):
        # Do not transform constructor arguments: sklearn clone needs identity.
        self.length_scale=length_scale;self.order_weights=order_weights
        self.max_order=max_order;self.categorical_last=categorical_last
        self.length_scale_bounds=length_scale_bounds;self.order_weights_bounds=order_weights_bounds
    @property
    def hyperparameters(self):
        return [Hyperparameter('length_scale','numeric',self.length_scale_bounds,np.size(self.length_scale)),
                Hyperparameter('order_weights','numeric',self.order_weights_bounds,np.size(self.order_weights))]
    def __call__(self,X,Y=None,eval_gradient=False):
        x=np.asarray(X,float);y=x if Y is None else np.asarray(Y,float)
        if eval_gradient and Y is not None:raise ValueError('Gradient only for same fit covariance')
        d=x.shape[1];m=int(self.max_order);ell=np.atleast_1d(np.asarray(self.length_scale,float));w=np.atleast_1d(np.asarray(self.order_weights,float))
        if d!=len(ell) or not 1<=m<=min(d,3) or len(w)!=m:raise ValueError('Kernel schema mismatch')
        kernels=[];ratios=[]
        for j in range(d):
            if self.categorical_last and j==d-1:distance=(x[:,j,None]!=y[None,:,j]).astype(float)
            else:distance=(x[:,j,None]-y[None,:,j])**2
            ratio=distance/ell[j]**2;kernels.append(np.exp(-.5*ratio))
            if eval_gradient:ratios.append(ratio)
        s1=sum(kernels);orders=[s1]
        if m>=2:
            s2=sum(k*k for k in kernels);e2=(s1*s1-s2)/2;orders.append(e2)
        if m>=3:
            s3=sum(k*k*k for k in kernels);orders.append((s1**3-3*s1*s2+2*s3)/6)
        norms=[math.comb(d,k) for k in range(1,m+1)]
        parts=[w[j]*orders[j]/norms[j] for j in range(m)]
        cov=sum(parts)
        if not eval_gradient:return cov
        grad=np.empty((*cov.shape,d+m),float)
        for j,(ki,ratio) in enumerate(zip(kernels,ratios)):
            coefficient=np.full_like(cov,w[0]/norms[0])
            if m>=2:coefficient+=w[1]*(s1-ki)/norms[1]
            if m>=3:coefficient+=w[2]*(e2-ki*(s1-ki))/norms[2]
            grad[:,:,j]=coefficient*ki*ratio
        for j in range(m):grad[:,:,d+j]=parts[j]
        return cov,grad
    def diag(self,X):return np.full(len(X),np.sum(self.order_weights))
    def is_stationary(self):return not self.categorical_last


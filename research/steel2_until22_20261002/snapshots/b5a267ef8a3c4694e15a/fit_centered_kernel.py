"""Fit-reference-centered normalized marginal interaction covariance.

Centering maps features relative to current fit inputs, not query populations.
Its scale and derivatives are recomputed at every hyperparameter evaluation.
Marginal centering does not establish ANOVA orthogonality on correlated inputs.
"""
import math
import numpy as np
from sklearn.gaussian_process.kernels import Kernel, Hyperparameter


class FitCenteredKernel(Kernel):
    def __init__(self,length_scale,order_weights,reference,max_order=3,
                 categorical_last=True,centered=True,marginal='rbf',
                 length_scale_bounds=(.5,40.),order_weights_bounds=(.001,3.)):
        self.length_scale=length_scale;self.order_weights=order_weights;self.reference=reference
        self.max_order=max_order;self.categorical_last=categorical_last
        self.centered=centered;self.marginal=marginal
        self.length_scale_bounds=length_scale_bounds;self.order_weights_bounds=order_weights_bounds

    @property
    def hyperparameters(self):
        return [Hyperparameter('length_scale','numeric',self.length_scale_bounds,np.size(self.length_scale)),
                Hyperparameter('order_weights','numeric',self.order_weights_bounds,np.size(self.order_weights))]

    def raw(self,a,b,ell,nominal=False):
        if nominal:
            ratio=(a[:,None]!=b[None,:]).astype(float)/ell**2
            k=np.exp(-.5*ratio);return k,k*ratio
        distance=np.abs(a[:,None]-b[None,:])/ell
        if self.marginal=='rbf':
            ratio=distance**2;k=np.exp(-.5*ratio);return k,k*ratio
        if self.marginal=='matern32':
            u=math.sqrt(3.)*distance;e=np.exp(-u);return (1+u)*e,u*u*e
        raise ValueError('Unknown marginal kernel')

    def field_covariance(self,x,y,j,ell,gradient=False):
        nominal=bool(self.categorical_last and j==x.shape[1]-1)
        xy,dxy=self.raw(x[:,j],y[:,j],ell,nominal)
        if not self.centered:return xy,dxy if gradient else None
        r=np.asarray(self.reference,float)
        same_x=x.shape==r.shape and np.array_equal(x,r)
        same_y=y.shape==r.shape and np.array_equal(y,r)
        rr,drr=(xy,dxy) if same_x and same_y else self.raw(r[:,j],r[:,j],ell,nominal)
        xr,dxr=(rr,drr) if same_x else self.raw(x[:,j],r[:,j],ell,nominal)
        ry,dry=(rr,drr) if same_y else self.raw(r[:,j],y[:,j],ell,nominal)
        mean=float(rr.mean());scale=max(1.-mean,1e-10)
        numerator=xy-xr.mean(1)[:,None]-ry.mean(0)[None,:]+mean
        value=numerator/scale
        if not gradient:return value,None
        dmean=float(drr.mean());dscale=-dmean if 1.-mean>1e-10 else 0.
        dnum=dxy-dxr.mean(1)[:,None]-dry.mean(0)[None,:]+dmean
        derivative=dnum/scale-numerator*dscale/(scale*scale)
        return value,derivative

    def __call__(self,X,Y=None,eval_gradient=False):
        x=np.asarray(X,float);y=x if Y is None else np.asarray(Y,float);r=np.asarray(self.reference,float)
        if eval_gradient and Y is not None:raise ValueError('Gradient only for same fit covariance')
        d=x.shape[1];m=int(self.max_order);ell=np.atleast_1d(np.asarray(self.length_scale,float));w=np.atleast_1d(np.asarray(self.order_weights,float))
        if r.ndim!=2 or r.shape[1]!=d or not len(r) or y.shape[1]!=d:raise ValueError('Invalid current-fit reference schema')
        if d!=len(ell) or not 1<=m<=min(3,d) or len(w)!=m:raise ValueError('Kernel schema mismatch')
        values=[];derivatives=[]
        for j in range(d):
            value,derivative=self.field_covariance(x,y,j,ell[j],eval_gradient)
            values.append(value)
            if eval_gradient:derivatives.append(derivative)
        s1=sum(values);orders=[s1]
        if m>=2:
            s2=sum(v*v for v in values);e2=(s1*s1-s2)/2.;orders.append(e2)
        if m>=3:
            s3=sum(v*v*v for v in values);orders.append((s1**3-3*s1*s2+2*s3)/6.)
        norms=[math.comb(d,o) for o in range(1,m+1)]
        parts=[w[o]*orders[o]/norms[o] for o in range(m)];cov=sum(parts)
        if not eval_gradient:return cov
        grad=np.empty((*cov.shape,d+m),float)
        for j,(v,dv) in enumerate(zip(values,derivatives)):
            coefficient=np.full_like(cov,w[0]/norms[0])
            if m>=2:coefficient+=w[1]*(s1-v)/norms[1]
            if m>=3:coefficient+=w[2]*(e2-v*(s1-v))/norms[2]
            grad[:,:,j]=coefficient*dv
        for o in range(m):grad[:,:,d+o]=parts[o]
        return cov,grad

    def diag(self,X):
        x=np.asarray(X,float);r=np.asarray(self.reference,float);values=[]
        for j,ell in enumerate(np.atleast_1d(self.length_scale)):
            if not self.centered:values.append(np.ones(len(x)));continue
            nominal=bool(self.categorical_last and j==x.shape[1]-1)
            rr,_=self.raw(r[:,j],r[:,j],ell,nominal);xr,_=self.raw(x[:,j],r[:,j],ell,nominal)
            mean=float(rr.mean());values.append((1.-2*xr.mean(1)+mean)/max(1.-mean,1e-10))
        d=len(values);w=np.atleast_1d(self.order_weights);s1=sum(values);orders=[s1]
        if self.max_order>=2:
            s2=sum(v*v for v in values);orders.append((s1*s1-s2)/2.)
        if self.max_order>=3:orders.append((s1**3-3*s1*s2+2*sum(v*v*v for v in values))/6.)
        return sum(w[o]*orders[o]/math.comb(d,o+1) for o in range(int(self.max_order)))

    def is_stationary(self):return not self.centered and not self.categorical_last

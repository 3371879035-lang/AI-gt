"""Nonlinear refit of response directions with fold-local shrinkage.
The non-core part of R15 is held fixed as an offset; only supplied training labels
enter the fit. A projected interaction is fitted inside, not after, the curve.
"""
import numpy as np
from copy import deepcopy
from scipy.optimize import least_squares
from sklearn.preprocessing import StandardScaler
from scipy.special import erf
from kernel15 import CORE

def fun_and_grad(q,k):
 if k=='tanh':v=np.tanh(q);return v,1-v*v
 if k=='erf':return erf(q),2/np.sqrt(np.pi)*np.exp(-q*q)
 if k=='atan':return np.arctan(q),1/(1+q*q)
 if k=='sin':return np.sin(q),np.cos(q)
 if k=='relu':return np.maximum(q,0),(q>0).astype(float)
 raise ValueError(k)

class ProjectedCore:
 def __init__(self,target='time',mode='pair',rotation_reg=10.,anchor=3.,signal='linear',offset='full'):
  self.target=target;self.mode=mode;self.rotation_reg=rotation_reg;self.anchor=anchor;self.signal=signal;self.offset=offset
 def evaluate(self,X,theta,jac=False):
  ref=self.ref;z=ref.coords(X);Z=np.clip(self.scale.transform(X[self.columns]),-4,4);n=len(ref.features);nt=len(theta)
  p=theta[:self.np];c=theta[self.np:self.np+self.nc];U=theta[self.np+self.nc:].reshape(self.nrot,-1) if self.nrot else None
  y=c[0]+c[1]*(X.spout_no.to_numpy()==2);J=np.zeros((len(X),nt)) if jac else None
  if jac:J[:,self.np]=1;J[:,self.np+1]=(X.spout_no.to_numpy()==2)
  for j,k in enumerate(ref.kinds):
   s=np.exp(p[2*j+1]);base=z[:,j]-p[2*j];q=s*base
   if self.mode=='main':q=q+Z@U[j]
   v,d=fun_and_grad(q,k);y=y+c[j+2]*v
   if jac:
    J[:,2*j]=-c[j+2]*d*s;J[:,2*j+1]=c[j+2]*d*s*base;J[:,self.np+j+2]=v
    if self.mode=='main':J[:,self.np+self.nc+j*Z.shape[1]:self.np+self.nc+(j+1)*Z.shape[1]]=c[j+2]*d[:,None]*Z
  if self.target=='time':
   s=np.exp(p[2*n]);u=z[:,n]-p[2*n+1];v=z[:,n+1]-p[2*n+2]
   if self.mode=='pair':u=u+Z@U[0];v=v+Z@U[1]
   q=s*u*v+p[2*n+3];f=np.tanh(q);g=c[-1]*(1-f*f);y=y+c[-1]*f
   if jac:
    J[:,2*n]=g*s*u*v;J[:,2*n+1]=-g*s*v;J[:,2*n+2]=-g*s*u;J[:,2*n+3]=g;J[:,self.np+self.nc-1]=f
    if self.mode=='pair':
     J[:,self.np+self.nc:self.np+self.nc+Z.shape[1]]=(g*s*v)[:,None]*Z;J[:,self.np+self.nc+Z.shape[1]:]=(g*s*u)[:,None]*Z
  return (y,J) if jac else y
 def fit(self,X,y,pred,ref):
  self.ref=deepcopy(ref);self.columns=CORE;self.scale=StandardScaler().fit(X[self.columns]);n=len(ref.features);self.np=len(ref.p);self.nc=len(ref.c);self.nrot=2 if self.mode=='pair' else n if self.mode=='main' else 0
  initial=np.r_[ref.p,ref.c,np.zeros(self.nrot*len(self.columns))]
  target=np.log(y[:,1]) if self.target=='time' else np.log(y[:,0])-.38*np.log(y[:,1])
  off=np.log(pred[:,1]) if self.target=='time' else np.log(pred[:,0])-.38*np.log(pred[:,1]);target=target-(off-ref.predict(X))
  # Scale every original-coordinate change by its empirical prediction sensitivity.
  _,j0=self.evaluate(X,initial,True);sens=np.maximum(np.sqrt(np.mean(j0*j0,axis=0)),1e-4)
  penalty=np.full(len(initial),self.anchor)*sens
  if self.nrot:penalty[-self.nrot*len(self.columns):]=self.rotation_reg*.1
  if self.signal=='soft_l1':
   def residual(theta):
    r=(self.evaluate(X,theta)-target)/.04;v=.04*np.sign(r)*np.sqrt(2*(np.sqrt(1+r*r)-1));return np.r_[v,penalty*(theta-initial)]
   jac='2-point'
  else:
   def residual(theta):return np.r_[self.evaluate(X,theta)-target,penalty*(theta-initial)]
   def jac(theta):return np.r_[self.evaluate(X,theta,True)[1],np.diag(penalty)]
  fit=least_squares(residual,initial,jac=jac,max_nfev=45,ftol=1e-7,xtol=1e-7,gtol=1e-7)
  self.theta=fit.x;self.diagnostics=dict(cost=float(fit.cost),nfev=fit.nfev,success=bool(fit.success),update_norm=float(np.linalg.norm(fit.x-initial)))
  return self
 def predict(self,X):
  d=self.evaluate(X,self.theta)-self.ref.predict(X)
  return np.c_[.38*d,d] if self.target=='time' else np.c_[d,np.zeros(len(X))]

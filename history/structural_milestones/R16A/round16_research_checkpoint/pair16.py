"""Interactions localized by derivatives of the learned coal/quality surface."""
import numpy as np
from copy import deepcopy
from sklearn.preprocessing import StandardScaler
from kernel15 import CORE

class PairDerivativeCorrection:
 def __init__(self,mode='rotation',alpha=1000,signal='mean',offset='full',coordinate='core',target='time'):
  self.mode=mode;self.alpha=alpha;self.signal=signal;self.offset=offset;self.coordinate=coordinate;self.target=target
 def raw(self,X):
  ref=self.ref;z=ref.coords(X);sp=(X.spout_no.to_numpy()==2).astype(float);a=ref.design(z,sp,ref.p)[0];n=len(ref.features)
  u=z[:,-2]-ref.p[2*n+1];v=z[:,-1]-ref.p[2*n+2];w=np.exp(ref.p[2*n]);q=w*u*v+ref.p[2*n+3];val=np.tanh(q);grad=ref.c[-1]*(1-val*val)
  Z=np.clip(self.input_scale.transform(X[self.columns]),-4,4)
  J=np.c_[grad,grad*w*v,grad*w*u]
  if self.mode=='rotation':return np.c_[J,np.einsum('ij,ik->ijk',J,Z).reshape(len(X),-1)]
  if self.mode=='gated':return np.c_[J,np.einsum('ij,ik->ijk',J,np.c_[np.tanh(Z),Z**2-1]).reshape(len(X),-1)]
  if self.mode=='curvature':
   H=-2*val*grad;JJ=np.c_[J,H,H*u,H*v,H*u*u,H*v*v,H*u*v]
   return np.c_[JJ,np.einsum('ij,ik->ijk',JJ,Z).reshape(len(X),-1)]
  if self.mode=='surface':
   return np.c_[u,v,u*v,u*u,v*v,u*u*v,u*v*v,val,grad,grad*u,grad*v,grad*u*u,grad*v*v,grad*u*v,np.tanh(u),np.tanh(v)]
  raise ValueError(self.mode)
 def fit(self,X,y,pred,ref):
  self.ref=deepcopy(ref);self.columns=CORE if self.coordinate=='core' else [c for c in X.columns if c!='total_press_diff'];self.input_scale=StandardScaler().fit(X[self.columns]);a=self.raw(X);self.basis_scale=StandardScaler().fit(a);a=np.clip(self.basis_scale.transform(a),-6,6)
  r=np.log(y/pred);r[:,0]-=.38*r[:,1];r=r[:,int(self.target=='time')]
  if self.signal=='sign':r=np.sign(r)*np.std(r)*np.sqrt(np.pi/2)
  elif self.signal=='huber':r=np.clip(r,-.04,.04)*1.46
  self.coef=np.linalg.solve(a.T@a+self.alpha*np.eye(a.shape[1]),a.T@(r-r.mean()))
  return self
 def predict(self,X):
  d=np.clip(self.basis_scale.transform(self.raw(X)),-6,6)@self.coef
  return np.c_[.38*d,d] if self.target=='time' else np.c_[d,np.zeros(len(X))]

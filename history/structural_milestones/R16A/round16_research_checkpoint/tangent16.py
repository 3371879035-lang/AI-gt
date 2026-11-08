"""Fold-local joint tangent refit around the complete frozen R15 predictor."""
import numpy as np
from copy import deepcopy

class TangentRefit:
 def __init__(self,target='time',alpha=100,signal='mean',weight=0,mode='all'):
  self.target=target;self.alpha=alpha;self.signal=signal;self.weight=weight;self.mode=mode
 def raw(self,X):
  m=self.ref;z=m.coords(X);sp=(X.spout_no.to_numpy()==2).astype(float);a=m.design(z,sp,m.p)[0];f=a@m.c
  if self.mode=='coeff':return a
  js=[]
  for j in range(len(m.p)):
   h=1e-4;p=m.p.copy();p[j]+=h;js.append((m.design(z,sp,p)[0]@m.c-f)/h)
  out=np.c_[a,np.column_stack(js)]
  return out
 def fit(self,X,y,pred,ref):
  self.ref=deepcopy(ref);a=self.raw(X);self.scale=np.maximum(np.sqrt(np.mean(a*a,axis=0)),1e-7);a/=self.scale
  r=np.log(y/pred);r[:,0]-=.38*r[:,1];r=r[:,int(self.target=='time')]
  if self.signal=='sign':r=np.sign(r)*np.std(r)*np.sqrt(np.pi/2)
  elif self.signal=='huber':r=np.clip(r,-.04,.04)*1.46
  w=(pred[:,int(self.target=='time')]/pred[:,int(self.target=='time')].mean())**self.weight
  self.coef=np.linalg.solve(a.T@(w[:,None]*a)+self.alpha*np.eye(a.shape[1]),a.T@(w*r))
  return self
 def predict(self,X):
  d=(self.raw(X)/self.scale)@self.coef
  return np.c_[.38*d,d] if self.target=='time' else np.c_[d,np.zeros(len(X))]

"""Response-coordinate transport: derivatives times bounded response coordinates."""
import numpy as np
from copy import deepcopy
from sklearn.preprocessing import StandardScaler
from kernel15 import CORE

class ResponseTransport:
 def __init__(self,target='time',mode='response',alpha=1000,signal='mean',order=1):
  self.target=target;self.mode=mode;self.alpha=alpha;self.signal=signal;self.order=order
 def raw(self,X):
  ref=self.ref;z=ref.coords(X);sp=(X.spout_no.to_numpy()==2).astype(float);a=ref.design(z,sp,ref.p)[0];f=a*ref.c
  ds=[]
  for j in range(len(ref.features)):
   h=.001;zp=z.copy();zm=z.copy();zp[:,j]+=h;zm[:,j]-=h
   fp=ref.design(zp,sp,ref.p)[0]*ref.c;fm=ref.design(zm,sp,ref.p)[0]*ref.c
   ds.append((fp[:,j+2]-fm[:,j+2])/(2*h) if self.order==1 else (fp[:,j+2]-2*f[:,j+2]+fm[:,j+2])/(h*h))
  J=np.column_stack(ds)
  if self.mode=='response':
   cols=[]
   for rr in [self.time,self.iron]:cols.append(rr.design(rr.coords(X),sp,rr.p)[0][:,1:]*rr.c[None,1:])
   Z=np.column_stack(cols);Z=(Z-self.mz)/self.sz if hasattr(self,'mz') else Z
  else:
   Z=np.clip(self.scale.transform(X[CORE]),-4,4)
   Z=np.c_[np.tanh(Z),Z*Z-1] if self.mode=='gated' else np.tanh(Z)
  return np.c_[J,np.einsum('ij,ik->ijk',J,Z).reshape(len(X),-1)]
 def fit(self,X,y,pred,time,iron):
  self.time=deepcopy(time);self.iron=deepcopy(iron);self.ref=self.time if self.target=='time' else self.iron;self.scale=StandardScaler().fit(X[CORE])
  if self.mode=='response':
   sp=(X.spout_no.to_numpy()==2).astype(float);Z=np.column_stack([r.design(r.coords(X),sp,r.p)[0][:,1:]*r.c[None,1:] for r in [self.time,self.iron]]);self.mz=Z.mean(0);self.sz=np.maximum(Z.std(0),1e-6)
  A=self.raw(X);self.bscale=StandardScaler().fit(A);A=np.clip(self.bscale.transform(A),-6,6)
  r=np.log(y/pred);r[:,0]-=.38*r[:,1];r=r[:,int(self.target=='time')]
  if self.signal=='sign':r=np.sign(r)*np.std(r)*np.sqrt(np.pi/2)
  elif self.signal=='huber':r=np.clip(r,-.04,.04)*1.46
  self.coef=np.linalg.solve(A.T@A+self.alpha*np.eye(A.shape[1]),A.T@(r-r.mean()))
  return self
 def predict(self,X):
  d=np.clip(self.bscale.transform(self.raw(X)),-6,6)@self.coef
  return np.c_[.38*d,d] if self.target=='time' else np.c_[d,np.zeros(len(X))]

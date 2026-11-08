"""Fold-local centered ANOVA Gaussian kernel; additive and interaction components.
No evaluation labels enter coordinate fitting or coefficient fitting.
"""
import numpy as np
from copy import deepcopy
from sklearn.preprocessing import StandardScaler
from scipy.linalg import eigh
from kernel15 import CORE

class Coordinates17:
 def __init__(self,kind='core'):self.kind=kind
 def raw(self,X):
  if self.kind in ['core','all']:
   return X[self.columns].to_numpy()
  sp=(X.spout_no.to_numpy()==2).astype(float)
  arr=[sp[:,None]]
  for ref in [self.time,self.iron]:
   z=ref.coords(X);v=ref.design(z,sp,ref.p)[0][:,2:]
   if self.kind=='response':arr.append(v)
   elif self.kind=='derivative':
    for j in range(len(ref.features)):
     zp=z.copy();zm=z.copy();zp[:,j]+=.001;zm[:,j]-=.001
     arr.append(((ref.design(zp,sp,ref.p)[0][:,j+2]-ref.design(zm,sp,ref.p)[0][:,j+2])/.002)[:,None])
    if len(ref.features)==4:arr.append(v[:,-1:])
  return np.column_stack(arr)
 def fit(self,X,time,iron):
  self.time=deepcopy(time);self.iron=deepcopy(iron)
  self.columns=CORE if self.kind=='core' else [c for c in X.columns if c!='total_press_diff']
  self.scaler=StandardScaler().fit(self.raw(X));return self
 def transform(self,X):return np.clip(self.scaler.transform(self.raw(X)),-5,5)

def signal_transform(r,kind):
 if kind=='mean':v=r.copy()
 elif kind=='sign':v=np.sign(r)*np.std(r,axis=0)*np.sqrt(np.pi/2)
 elif kind=='root':
  # Normalise to unit small-signal gain under a Gaussian reference, derived from moments.
  from scipy.special import gamma
  sd=np.std(r,axis=0);v=np.sign(r)*np.sqrt(abs(r)/sd)*sd/(.5*2**(-.25)*gamma(.25)/np.sqrt(np.pi))
 else:raise ValueError(kind)
 return v-v.mean(0)

class AnovaKernel17:
 def __init__(self,coordinate='core',bandwidth=1.5,order=2,alpha=100,signal='mean'):
  self.coordinate=coordinate;self.bandwidth=bandwidth;self.order=order;self.alpha=alpha;self.signal=signal
 def kernels(self,Z,train=False):
  d=self.Z.shape[1];n=len(Z);m=len(self.Z)
  E=[np.ones((n,m)),np.zeros((n,m)),np.zeros((n,m)),np.zeros((n,m))]
  if train:self.means=[];self.grands=[]
  for j in range(d):
   K=np.exp(-.5*((Z[:,j,None]-self.Z[None,:,j])/self.bandwidth)**2)
   if train:self.means.append(K.mean(0));self.grands.append(float(K.mean()))
   K-=K.mean(1)[:,None];K-=self.means[j][None,:];K+=self.grands[j]
   for o in [3,2,1]:E[o]+=E[o-1]*K
  return E[1:]
 def setup(self,X,time,iron):
  self.coord=Coordinates17(self.coordinate).fit(X,time,iron);self.Z=self.coord.transform(X)
  KK=self.kernels(self.Z,True);self.norms=[max(float(np.mean(np.diag(K))),1e-10) for K in KK]
  return [K/s for K,s in zip(KK,self.norms)]
 def fit(self,X,y,pred,time,iron):
  K=self.setup(X,time,iron)[self.order-1]
  r=np.log(y/pred);self.coef=np.linalg.solve(K+self.alpha*np.eye(len(K)),signal_transform(r,self.signal));return self
 def predict(self,X):return self.kernels(self.coord.transform(X))[self.order-1]@self.coef/self.norms[self.order-1]

"""Linearized rotations of learned response axes; fold-local supervised basis.
The Jacobian reuses each response curve derivative across all input directions.
No observation ID, ordering or evaluation target enters model fitting.
"""
import numpy as np
from scipy.special import erf,expit
from sklearn.preprocessing import StandardScaler

class RotationBasis15:
 def __init__(self,target='iron',mode='all',normalize=True):
  self.target=target;self.mode=mode;self.normalize=normalize
 def raw(self,X):
  ref=self.reference
  z=ref.coords(X);sp=(X.spout_no.to_numpy()==2).astype(float)
  B=ref.design(z,sp,ref.p)[0]
  Z=np.clip(self.input_scale.transform(X[self.columns].to_numpy()),-4,4)
  J=[]
  # Analytic gradients by central difference of the exact fitted design.
  for j in range(len(ref.kinds)):
   zz=z.copy();zz[:,j]+=1e-4
   dz=(ref.design(zz,sp,ref.p)[0][:,j+2]-B[:,j+2])/1e-4
   J.append(dz*ref.c[j+2])
  J=np.column_stack(J)
  if self.mode=='all': A=np.einsum('ij,ik->ijk',J,Z).reshape(len(X),-1)
  elif self.mode=='core':
   A=np.einsum('ij,ik->ijk',J,Z).reshape(len(X),-1)
  elif self.mode=='quadratic':
   A=np.einsum('ij,ik->ijk',J,np.c_[Z,Z**2-1]).reshape(len(X),-1)
  elif self.mode=='shared': A=np.c_[J*Z[:,:J.shape[1]],J.sum(1)[:,None]*Z]
  return np.c_[J,A]
 def fit(self,X,reference):
  self.reference=reference
  self.columns=[c for c in X.columns if c!='total_press_diff']
  if self.mode=='core':
   self.columns=['spout_no','air_volume','oxygen','pig','consumption','fuel_rate','hot_air_temp','total_press_diff','air_press_ratio','furnace_throat_temp','coal_rate','all_quality']
  self.input_scale=StandardScaler().fit(X[self.columns].to_numpy())
  a=self.raw(X);self.basis_scale=StandardScaler().fit(a)
  return self
 def transform(self,X):
  a=self.raw(X)
  return np.clip(self.basis_scale.transform(a),-6,6) if self.normalize else a-self.basis_scale.mean_

class RotationCorrection15:
 def __init__(self,target='iron',mode='all',alpha=1000,signal='mean'):
  self.target=target;self.mode=mode;self.alpha=alpha;self.signal=signal
 def fit(self,X,y,pred,reference):
  self.basis=RotationBasis15(self.target,self.mode).fit(X,reference);a=self.basis.transform(X)
  r=np.log(y/pred);r[:,0]-=.38*r[:,1];r=r[:,0 if self.target=='iron' else 1]
  if self.signal=='sign':r=np.sign(r)*np.std(r)*np.sqrt(np.pi/2)
  r-=r.mean();self.coef=np.linalg.solve(a.T@a+self.alpha*np.eye(a.shape[1]),a.T@r)
  return self
 def predict(self,X):return self.basis.transform(X)@self.coef

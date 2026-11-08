"""Independent implementation of orthogonalized response-curvature features.
This is not asserted to reproduce the unavailable incumbent R17 curvature code.
"""
import numpy as np
from copy import deepcopy
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from scipy.linalg import lstsq
from kernel15 import CORE
class CurvatureCorrection18:
 def __init__(self,target='iron',alpha=100000.,signal='mean',degree=2):
  self.target=target;self.alpha=alpha;self.signal=signal;self.degree=degree
 def raw(self,X):
  ref=self.ref;z=ref.coords(X);sp=(X.spout_no.to_numpy()==2).astype(float);B=ref.design(z,sp,ref.p)[0];zz=np.clip(self.xs.transform(X[CORE].to_numpy()),-4,4);p=self.poly.transform(zz)
  der=[];curv=[];h=.002
  for j in range(len(ref.kinds)):
   zp=z.copy();zm=z.copy();zp[:,j]+=h;zm[:,j]-=h
   up=ref.design(zp,sp,ref.p)[0][:,j+2];dn=ref.design(zm,sp,ref.p)[0][:,j+2];f=B[:,j+2]
   der.append((up-dn)/(2*h)*ref.c[j+2]);curv.append((up+dn-2*f)/h**2*ref.c[j+2])
  der=np.column_stack(der);curv=np.column_stack(curv)
  A=np.einsum('ij,ik->ijk',curv,p).reshape(len(X),-1)
  L=np.c_[np.ones(len(X)),zz,B[:,2:],der,np.einsum('ij,ik->ijk',der,zz).reshape(len(X),-1)]
  return A,L
 def fit(self,X,y,reference,pred):
  self.ref=deepcopy(reference);self.xs=StandardScaler().fit(X[CORE].to_numpy());zz=np.clip(self.xs.transform(X[CORE].to_numpy()),-4,4);self.poly=PolynomialFeatures(degree=self.degree,include_bias=True).fit(zz)
  A,L=self.raw(X);self.proj=lstsq(L,A,cond=1e-6,lapack_driver='gelsd')[0];A=A-L@self.proj
  self.bs=StandardScaler().fit(A);A=np.clip(self.bs.transform(A),-6,6)
  r=np.log(y/pred);r[:,0]-=.38*r[:,1];r=r[:,0 if self.target=='iron' else 1]
  if self.signal=='sign':r=np.sign(r)*r.std()*np.sqrt(np.pi/2)
  elif self.signal=='root':r=np.sign(r)*np.sqrt(abs(r)*r.std())
  r=r-r.mean();self.coef=np.linalg.solve(A.T@A+self.alpha*np.eye(A.shape[1]),A.T@r)
  return self
 def predict(self,X):
  A,L=self.raw(X);A=np.clip(self.bs.transform(A-L@self.proj),-6,6);d=A@self.coef
  return np.c_[d,np.zeros(len(d))] if self.target=='iron' else np.c_[.38*d,d]

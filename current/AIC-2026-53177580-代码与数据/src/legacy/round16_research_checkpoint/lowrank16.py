"""Convex trace-norm shrinkage of a symmetric interaction matrix.
A low-rank quadratic form shares interactions across input pairs. All centering,
coordinate fitting and coefficients are local to the supplied training data.
"""
import numpy as np
from sklearn.preprocessing import StandardScaler
from kernel15 import CORE
from copy import deepcopy

class LowRankInteraction:
 def __init__(self,target='iron',coordinate='response',penalty=.001,signal='mean',iterations=120):
  self.target=target;self.coordinate=coordinate;self.penalty=penalty;self.signal=signal;self.iterations=iterations
 def coords(self,X):
  if self.coordinate=='response':
   sp=(X.spout_no.to_numpy()==2).astype(float);a=np.column_stack([r.design(r.coords(X),sp,r.p)[0][:,1:] for r in [self.time,self.iron]])
  else:a=X[CORE].to_numpy()
  z=np.clip(self.scaler.transform(a),-4,4)
  return z@self.rotation
 def raw(self,Z):return np.einsum('ni,nj->nij',Z,Z).reshape(len(Z),-1)/Z.shape[1]
 def fit(self,X,y,pred,time,iron):
  self.time=deepcopy(time);self.iron=deepcopy(iron)
  if self.coordinate=='response':
   sp=(X.spout_no.to_numpy()==2).astype(float);a=np.column_stack([r.design(r.coords(X),sp,r.p)[0][:,1:] for r in [self.time,self.iron]])
  else:a=X[CORE].to_numpy()
  self.scaler=StandardScaler().fit(a);z=np.clip(self.scaler.transform(a),-4,4);cov=z.T@z/len(z);v,u=np.linalg.eigh(cov);self.rotation=(u/np.sqrt(.2+.8*np.maximum(v,0)))@u.T
  Z=self.coords(X);d=Z.shape[1];A=self.raw(Z);self.mean=A.mean(0);A-=self.mean;G=A.T@A/len(A)
  r=np.log(y/pred);r[:,0]-=.38*r[:,1];r=r[:,int(self.target=='time')]
  if self.signal=='sign':r=np.sign(r)*np.std(r)*np.sqrt(np.pi/2)
  r-=r.mean();b=A.T@r/len(A);L=np.linalg.eigvalsh(G)[-1]+1e-9
  w=np.zeros(d*d);u=w.copy();t=1.;old=0
  for it in range(self.iterations):
   V=(u-(G@u-b)/L).reshape(d,d);V=(V+V.T)*.5;val,vec=np.linalg.eigh(V);val=np.sign(val)*np.maximum(abs(val)-self.penalty/L,0);wn=((vec*val)@vec.T).reshape(-1)
   tt=(1+np.sqrt(1+4*t*t))/2;u=wn+(t-1)/tt*(wn-w);t=tt;err=np.max(abs(wn-w));w=wn
   if err<1e-8:break
  self.W=w;self.diagnostics=dict(rank=int(np.sum(abs(val)>1e-7)),iterations=it+1,lipschitz=float(L),frobenius=float(np.linalg.norm(w)))
  return self
 def predict(self,X):
  d=(self.raw(self.coords(X))-self.mean)@self.W
  return np.c_[.38*d,d] if self.target=='time' else np.c_[d,np.zeros(len(X))]

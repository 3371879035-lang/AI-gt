"""Exact residual kernel experiments with shared eigen-computation.
Each training fold fits transforms and uses only that fold's labels. All candidate
alphas and target transforms share one Gram eigendecomposition per kernel.
"""
import numpy as np
from scipy.linalg import eigh
from sklearn.preprocessing import StandardScaler,QuantileTransformer
from sklearn.decomposition import PCA

CORE=['spout_no','air_volume','oxygen','pig','consumption','fuel_rate','hot_air_temp','total_press_diff','air_press_ratio','furnace_throat_temp','coal_rate','all_quality']
class KernelCoordinates:
 def __init__(self,coordinate):self.coordinate=coordinate
 def fit(self,X):
  self.columns=CORE if self.coordinate=='core' else [c for c in X.columns if c!='total_press_diff']
  a=X[self.columns].to_numpy()
  self.scale=StandardScaler().fit(a);z=self.scale.transform(a)
  if self.coordinate=='white':
   cov=np.cov(z,rowvar=False);v,u=np.linalg.eigh(cov);self.rotation=(u/np.sqrt(.1+.9*np.maximum(v,0)))@u.T
  return self
 def transform(self,X):
  z=np.clip(self.scale.transform(X[self.columns].to_numpy()),-4,4)
  if self.coordinate=='white':z=z@self.rotation
  return z

def kernel(a,b,kind):
 d=a.shape[1]
 if kind.startswith('poly'):
  p=int(kind[4:]);aa=(1+np.sum(a*a,axis=1)/d)**(p/2);bb=(1+np.sum(b*b,axis=1)/d)**(p/2)
  return (1+a@b.T/d)**p/aa[:,None]/bb[None,:]
 if kind.startswith('ntk'):
  depth=int(kind[3:]);a=np.c_[a/np.sqrt(d),np.ones(len(a))];b=np.c_[b/np.sqrt(d),np.ones(len(b))]
  qa=np.sum(a*a,axis=1);qb=np.sum(b*b,axis=1);norm=np.sqrt(qa[:,None]*qb[None,:]);cov=a@b.T;theta=cov.copy()
  for _ in range(depth):
   corr=np.clip(cov/norm,-1,1);angle=np.arccos(corr);dot=1-angle/np.pi
   cov=norm*(np.sqrt(np.maximum(0,1-corr*corr))+(np.pi-angle)*corr)/np.pi
   theta=cov+dot*theta
  return theta/(depth+1)/norm
 raise ValueError(kind)

class ResidualKernel15:
 def __init__(self,coordinate='white',kind='ntk2',alpha=100.,signal='sign',offset='train'):
  self.coordinate=coordinate;self.kind=kind;self.alpha=alpha;self.signal=signal;self.offset=offset
 def fit(self,X,y,pred):
  self.coord=KernelCoordinates(self.coordinate).fit(X);self.z=self.coord.transform(X)
  r=np.log(y/pred);r[:,0]-=.38*r[:,1]
  if self.signal=='sign':r=np.sign(r)*np.std(r,axis=0)*np.sqrt(np.pi/2)
  r=r-r.mean(0)
  K=kernel(self.z,self.z,self.kind);self.kmean=K.mean(0);self.kall=K.mean();K=K-self.kmean[None,:]-self.kmean[:,None]+self.kall
  self.coef=np.linalg.solve(K+self.alpha*np.eye(len(K)),r)
  return self
 def predict(self,X):
  K=kernel(self.coord.transform(X),self.z,self.kind);K=K-K.mean(1)[:,None]-self.kmean[None,:]+self.kall
  out=K@self.coef;out[:,0]+=.38*out[:,1];return out

"""Fold-local additive nuisance correction and cross-fitting proxy.
The proxy uses only the current outer-training set's internally cross-fitted R8
predictions. It is not falsely called a full nested R16 cross-fit.
"""
import numpy as np
from sklearn.preprocessing import StandardScaler,SplineTransformer,QuantileTransformer
from scipy.special import ndtri
from copy import deepcopy
from kernel15 import CORE
from anova17 import signal_transform,Coordinates17

class AdditiveCorrection17:
 def __init__(self,columns='aux',basis='spline',alpha=1000,signal='mean',source='train',orthogonal=True):
  self.columns=columns;self.basis=basis;self.alpha=alpha;self.signal=signal;self.source=source;self.orthogonal=orthogonal
 def raw(self,X):
  z=self.scaler.transform(X[self.cols]);z=np.clip(z,-5,5)
  if self.basis=='spline':return self.spline.transform(z)
  if self.basis=='rank':z=np.clip(ndtri(np.clip(self.quantile.transform(X[self.cols]),.001,.999)),-3.1,3.1)
  return np.c_[z,z*z,(z*z-3)*z]
 def prep(self,X,time,iron):
  self.cols=[c for c in X.columns if c not in CORE] if self.columns=='aux' else [c for c in X.columns if c!='total_press_diff']
  self.scaler=StandardScaler().fit(X[self.cols]);z=np.clip(self.scaler.transform(X[self.cols]),-5,5)
  if self.basis=='spline':self.spline=SplineTransformer(n_knots=4,degree=3,knots='quantile',include_bias=False,extrapolation='linear').fit(z)
  if self.basis=='rank':self.quantile=QuantileTransformer(n_quantiles=min(300,len(X)),output_distribution='uniform').fit(X[self.cols])
  A=self.raw(X)
  if self.orthogonal:
   self.ref=Coordinates17('response').fit(X,time,iron);B=np.c_[np.ones(len(X)),self.ref.transform(X)];self.proj=np.linalg.solve(B.T@B+1e-5*np.eye(B.shape[1]),B.T@A);A=A-B@self.proj
  self.bs=StandardScaler().fit(A);return np.clip(self.bs.transform(A),-6,6)
 def features(self,X):
  A=self.raw(X)
  if self.orthogonal:A-=np.c_[np.ones(len(X)),self.ref.transform(X)]@self.proj
  return np.clip(self.bs.transform(A),-6,6)
 def fit(self,X,y,pred,time,iron,inner=None,ptr8=None):
  A=self.prep(X,time,iron);r=np.log(y/pred)
  if self.source=='proxy':r+=np.log(ptr8/inner)
  elif self.source=='r8oof':r=np.log(y/inner)
  r[:,0]-=.38*r[:,1];r=signal_transform(r,self.signal)
  self.coef=np.linalg.solve(A.T@A+self.alpha*np.eye(A.shape[1]),A.T@r);return self
 def predict(self,X):
  d=self.features(X)@self.coef;d[:,0]+=.38*d[:,1];return d

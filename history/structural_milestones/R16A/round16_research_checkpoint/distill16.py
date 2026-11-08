"""Projection of a fold-trained teacher onto compact response coordinates.
Uses teacher predictions and unlabeled inputs only, not held-out targets.
"""
import numpy as np
from sklearn.preprocessing import StandardScaler,PolynomialFeatures,SplineTransformer
from copy import deepcopy
from tangent16 import TangentRefit
from pair16 import PairDerivativeCorrection

class TeacherProjection:
 def __init__(self,target='time',basis='tangent',alpha=10.,pool='context'):
  self.target=target;self.basis=basis;self.alpha=alpha;self.pool=pool
 def fit(self,train,context,teacher,ref):
  self.ref=deepcopy(ref);source=context if self.pool=='context' else train
  if self.basis=='tangent':
   self.generator=TangentRefit(self.target,mode='all');self.generator.ref=self.ref
  else:
   self.generator=TangentRefit(self.target,mode='coeff');self.generator.ref=self.ref
  a=self.generator.raw(source);self.scale=np.maximum(np.sqrt(np.mean(a*a,axis=0)),1e-6);a/=self.scale
  p=teacher.predict(source);t=np.log(p[:,1]) if self.target=='time' else np.log(p[:,0])-.38*np.log(p[:,1]);res=t-self.ref.predict(source)
  self.coef=np.linalg.solve(a.T@a+self.alpha*np.eye(a.shape[1]),a.T@res)
  return self
 def predict_core(self,X):return self.ref.predict(X)+(self.generator.raw(X)/self.scale)@self.coef
 def delta(self,X,pred):
  t=np.log(pred[:,1]) if self.target=='time' else np.log(pred[:,0])-.38*np.log(pred[:,1]);d=self.predict_core(X)-t
  return np.c_[.38*d,d] if self.target=='time' else np.c_[d,np.zeros(len(X))]

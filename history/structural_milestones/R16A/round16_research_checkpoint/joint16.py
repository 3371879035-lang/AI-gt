import numpy as np
from pair16 import PairDerivativeCorrection
from transport16 import ResponseTransport

class JointResponseCorrection:
 def __init__(self,pair_alpha=100,transport_alpha=100,signal='mean'):
  self.pair_alpha=pair_alpha;self.transport_alpha=transport_alpha;self.signal=signal
 def matrix(self,X):
  a=np.clip(self.pair.basis_scale.transform(self.pair.raw(X)),-6,6)
  b=np.clip(self.transport.bscale.transform(self.transport.raw(X)),-6,6)
  return np.c_[a,b]
 def fit(self,X,y,pred,time,iron):
  self.pair=PairDerivativeCorrection(mode='gated',alpha=self.pair_alpha,signal='mean',target='time').fit(X,y,pred,time)
  self.transport=ResponseTransport(target='time',mode='response',alpha=self.transport_alpha,signal='mean',order=1).fit(X,y,pred,time,iron)
  A=self.matrix(X);n1=len(self.pair.coef);pen=np.r_[np.full(n1,self.pair_alpha),np.full(A.shape[1]-n1,self.transport_alpha)]
  r=np.log(y[:,1]/pred[:,1]);r-=r.mean()
  if self.signal=='sign':r=np.sign(r)*np.std(r)*np.sqrt(np.pi/2)
  self.coef=np.linalg.solve(A.T@A+np.diag(pen),A.T@r)
  return self
 def predict(self,X):
  d=self.matrix(X)@self.coef;return np.c_[.38*d,d]

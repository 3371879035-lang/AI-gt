"""Frozen Round15 research predictor. No IDs or held-out labels are features."""
from setup15 import *
sys.path.insert(0,str(ALT/'experiment14'))
from model14 import Round14Regressor
from structured15 import StructuredGenerator
from rotation15 import RotationCorrection15
from kernel15 import ResidualKernel15

class Round15Regressor:
 def fit(self,X,y,context,inner_offset,baseline=None):
  self.base=Round14Regressor().fit(X,y,context,inner_offset) if baseline is None else baseline
  b=self.base.r12.base.base;self.time=b.base.base.time_scale;self.iron=b.base.base.iron_center;ptr=b.predict(X)
  self.rotation=RotationCorrection15(target='time',mode='core',alpha=10000,signal='sign').fit(X,y,ptr,self.time)
  self.kernel=ResidualKernel15(coordinate='core',kind='ntk2',alpha=100,signal='mean').fit(X,y,ptr)
  self.center=TimeCenterCorrection().fit(X,y,b,context,original_time=self.base.gen13.time)
  self.shared=StructuredGenerator(target='time',width='shared',center_reg=3.,tie_amp=1000.,centers='median').fit(X,y,self.time,context,ptr)
  return self
 def deltas(self,X):
  d=self.rotation.predict(X);rotation=np.c_[.38*d,d]
  kernel=self.kernel.predict(X)
  old=.5*self.time.predict(X)+.25*self.base.gen13.time.predict(X)+.25*self.center.alternative.predict(X)
  dt=self.shared.predict(X)-old;shared=np.c_[.38*dt,dt]
  return rotation,kernel,shared
 def predict(self,X):
  a,b,c=self.deltas(X);return self.base.predict(X)*np.exp(a+.5*b+.25*c)

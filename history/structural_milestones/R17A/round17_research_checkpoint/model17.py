"""Frozen R17: finite amplitude shrinkage plus centered additive responses.
Every supervised estimator receives only its explicitly supplied training labels.
"""
from env17 import *
from lattice17 import LatticePosterior17
from anova17 import AnovaKernel17
from additive17 import AdditiveCorrection17

class Round17Regressor:
 def __init__(self,config=None):
  self.config=json.loads((ROOT17/'frozen17.json').read_text()) if config is None else config
 def fit(self,X,y,context,inner_offset,baseline=None):
  y=np.asarray(y,float)
  if y.shape!=(len(X),2) or not np.isfinite(y).all() or (y<=0).any():raise ValueError('Expected two positive finite target columns.')
  if np.asarray(inner_offset).shape!=y.shape:raise ValueError('Inner OOF shape does not match training labels.')
  self.base=Round16Regressor().fit(X,y,context,inner_offset) if baseline is None else baseline
  p=self.base.predict(X);t=self.base.base.time;i=self.base.base.iron
  self.lattice=LatticePosterior17(**self.config['lattice']).fit(X,y,p,t,context)
  self.anova=AnovaKernel17(**self.config['anova']).fit(X,y,p,t,i)
  self.additive=AdditiveCorrection17(**self.config['additive']).fit(X,y,p,t,i,inner=inner_offset,ptr8=self.r8().predict(X))
  self.training_rows=len(X)
  return self
 def r12(self):return self.base.base.base.r12
 def r8(self):return self.r12().base.base
 def deltas(self,X,pred=None):
  p=self.base.predict(X) if pred is None else pred
  return dict(lattice=self.lattice.predict(X),anova=self.anova.predict(X),additive=self.additive.predict(X),old_pair=self.r12().pair.predict(X),old_r8=np.log(self.r8().predict(X)/p))
 def predict(self,X):
  p=self.base.predict(X);d=self.deltas(X,p);delta=np.zeros_like(p)
  for key,step in self.config['steps'].items():delta+=d[key]*np.asarray(step)[None,:]
  out=p*np.exp(delta)
  if not np.isfinite(out).all() or (out<=0).any():raise ValueError('Nonfinite/nonpositive predictions.')
  return out

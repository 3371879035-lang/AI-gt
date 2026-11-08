"""Frozen target-specific structural predictor for synthetic_semifinal_v2."""
from setup16 import *
from pair16 import PairDerivativeCorrection
from transport16 import ResponseTransport
from lowrank16 import LowRankInteraction
from joint16 import JointResponseCorrection

class Round16Regressor:
 def __init__(self,config=None):self.config=json.loads((ROOT16/'frozen16.json').read_text()) if config is None else config
 def fit(self,X,y,context,inner_offset,baseline=None):
  self.base=Round15Regressor().fit(X,y,context,inner_offset) if baseline is None else baseline
  pt=self.base.predict(X);tm=self.base.time;im=self.base.iron;cfg=self.config
  def kw(name):return {k:v for k,v in cfg[name].items() if k not in ['step','output_column']}
  self.iron_surface=PairDerivativeCorrection(**kw('iron_surface')).fit(X,y,pt,tm)
  self.iron_transport=ResponseTransport(**kw('iron_transport')).fit(X,y,pt,tm,im)
  self.iron_lowrank=LowRankInteraction(**kw('iron_lowrank')).fit(X,y,pt,tm,im)
  self.time_joint=JointResponseCorrection(**kw('time_joint')).fit(X,y,pt,tm,im)
  return self
 def deltas(self,X):
  a=self.iron_surface.predict(X);b=self.iron_transport.predict(X);c=self.iron_lowrank.predict(X);d=self.time_joint.predict(X)
  return {'iron_surface':a,'iron_transport':b,'iron_lowrank':c,'time_joint':d}
 def predict(self,X):
  p=self.base.predict(X);d=self.deltas(X);delta=np.zeros_like(p)
  for key in ['iron_surface','iron_transport','iron_lowrank']:delta[:,0]+=self.config[key]['step']*d[key][:,0]
  delta[:,1]=self.config['time_joint']['step']*d['time_joint'][:,1]
  return p*np.exp(delta)

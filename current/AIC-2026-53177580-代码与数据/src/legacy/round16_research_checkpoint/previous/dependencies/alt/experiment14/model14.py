"""Frozen complementary-structure predictor.

Only labels supplied to fit() are used in new fits. Released input features may
be supplied as unlabelled context for the curve-coordinate estimates. No IDs or
row order are predictor variables. OOF selection history is documented separately.
"""
from pathlib import Path
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parent
R12=ROOT.parent/'work/round12_research_package'
R13=ROOT.parent/'work/round13_structured_search_checkpoint'
sys.path.insert(0,str(R12/'round12'))
from round12_model import Round12Regressor
sys.path.insert(0,str(R13/'round10'))
from candidate10 import LatentOnlyRegressor
sys.path.insert(0,str(R13/'round13/generator'))
from mixed_generator_model import MixedGeneratorCorrection
from curve14 import Curve14
from residual14 import Residual14

class Round14Regressor:
 def __init__(self,config=None):self.config=json.loads((ROOT/'frozen14.json').read_text()) if config is None else config
 def fit(self,X,y,context,inner_offset):
  self.r12=Round12Regressor().fit(X,y)
  r8=self.r12.base.base
  self.latent13=LatentOnlyRegressor().fit(X,y,base=r8,inner_offset=inner_offset)
  self.gen13=MixedGeneratorCorrection().fit(X,y,baseline=r8,context=context)
  self.corrections=[]
  for entry in self.config['corrections']:
   kw=entry['config']
   if entry['family']=='residual':
    model=Residual14(**kw).fit(X,y,self.r12.base.predict(X),self.r12.base.reference('time'),self.r12.base.reference('iron'))
   else:
    model=Curve14(**kw).fit(X,y,self.r12.base.reference(kw['target']),context=context)
   self.corrections.append((entry,model))
  return self
 def branches(self,X):return self.r12.predict(X),self.gen13.predict(X,self.latent13)
 def predict(self,X):
  p12,p13=self.branches(X);p=p12+(p13-p12)*np.asarray(self.config['branch13_weights']);delta=np.zeros_like(p)
  for entry,m in self.corrections:
   if entry['family']=='residual':d=m.predict(X)
   else:
    target=entry['config']['target'];v=m.predict(X)-self.r12.base.reference(target).predict(X)
    d=np.c_[.38*v,v] if target=='time' else np.c_[v,np.zeros(len(v))]
   delta+=entry['step']*d
  return p*np.exp(delta)

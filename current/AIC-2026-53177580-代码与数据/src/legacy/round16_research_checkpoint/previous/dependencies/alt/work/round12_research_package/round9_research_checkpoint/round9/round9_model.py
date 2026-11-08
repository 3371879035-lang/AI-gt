"""Round-nine predictor and a separately labeled transductive variant.

No identifier, row index or hidden label enters any fit. Each component's finite
structure selection uses only fit labels. Frozen mixture choices are development
choices; they are not claimed to be independent evaluations of model selection.
"""
from pathlib import Path
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'round8_research_checkpoint'/'round8'))
from round8_model import Round8Regressor,FEATURES
sys.path.insert(0,str(ROOT))
from structure_model import StructureLibrary
from wmape_structure_model import WMAPEStructureLibrary
from recursive_structure_model import RecursiveStructure
from context_model import ContextShape

class Round9Regressor:
 def __init__(self,config=None):
  self.config=json.loads((ROOT/'round9_config.json').read_text()) if config is None else config
 def reference(self,target):
  return self.base.base.base.time_scale if target=='time' else self.base.base.base.iron_center
 def fit(self,X,y,unlabeled_context=None):
  X=X[FEATURES];y=np.asarray(y,dtype=float)
  self.base=Round8Regressor().fit(X,y);self.components=[];self.context_components=[];self.fit_reports=[]
  for entry in self.config['inductive_components']:
   kw=entry['model'];ref=self.reference(kw['target']);kind=entry['family']
   if kind=='recursive':
    search=RecursiveStructure(**kw).fit(X,y,ref);model=search.models[min(entry['round_index'],len(search.models)-1)];report=search.history
   else:
    cls=StructureLibrary if kind=='structure' else WMAPEStructureLibrary
    model=cls(**kw)
    if kind=='wmape_structure':model.fit(X,y,ref,self.base.predict(X))
    else:model.fit(X,y,ref)
    model.frozen(entry['temperature'],entry['edit_penalty']);report=model.fit_report
   self.components.append((entry,model));self.fit_reports.append({'family':kind,'target':kw['target'],'details':report})
  if unlabeled_context is not None:self.fit_context(X,y,unlabeled_context)
  return self
 def fit_context(self,X,y,context):
  self.context_components=[]
  for entry in self.config['transductive_components']:
   kw=entry['model'];target=kw['target'];yt=np.log(y[:,1]) if target=='time' else np.log(y[:,0])-.38*np.log(y[:,1])
   model=ContextShape(**kw).fit(X[FEATURES],yt,self.reference(target),context[FEATURES])
   self.context_components.append((entry,model))
  return self
 def predict(self,X,mode='inductive'):
  X=X[FEATURES];pred=self.base.predict(X);delta=np.zeros_like(pred)
  for entry,model in self.components:
   target=entry['model']['target'];p=model.predict(X) if entry['family']=='recursive' else model.predict_frozen(X)
   d=p-self.reference(target).predict(X)
   delta+=entry['step']*(np.c_[.38*d,d] if target=='time' else np.c_[d,np.zeros(len(d))])
  if mode=='transductive':
   if not self.context_components:raise ValueError('Transductive mode requires fit_context using unlabeled features.')
   for entry,model in self.context_components:
    target=entry['model']['target'];d=model.predict(X)-self.reference(target).predict(X)
    delta+=entry['step']*(np.c_[.38*d,d] if target=='time' else np.c_[d,np.zeros(len(d))])
  elif mode!='inductive':raise ValueError('mode must be inductive or transductive')
  return pred*np.exp(delta)

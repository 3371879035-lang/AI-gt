"""Finite joint structure search followed by joint continuous refitting.

The per-fit history records actually visited structures and terminates revisits.
This is a task-specific search adaptation, not a Dream-RSI/RRSI harness replica.
"""
import numpy as np
from copy import deepcopy
from structure_model import StructureLibrary
from round6_shapes import Shape6
class RecursiveStructure:
 def __init__(self,target='time',center_reg=3,edit_budget=2,penalty=1.,max_rounds=2,weight_power=0.):
  self.target=target;self.center_reg=center_reg;self.edit_budget=edit_budget;self.penalty=penalty;self.max_rounds=max_rounds;self.weight_power=weight_power
 def fit(self,X,y,reference):
  current=deepcopy(reference);self.history=[];self.models=[];seen=set()
  yt=np.log(y[:,1]) if self.target=='time' else np.log(y[:,0])-.38*np.log(y[:,1])
  for round_no in range(self.max_rounds):
   lib=StructureLibrary(target=self.target,center_reg=self.center_reg,weight_power=self.weight_power).fit(X,y,current)
   criterion=lib.sse/(2*lib.sigma2)+self.penalty*lib.changed;criterion=np.where(lib.changed<=self.edit_budget,criterion,np.inf);order=np.argsort(criterion)
   choice=None
   for ix in order:
    if not np.isfinite(criterion[ix]):break
    opts=[lib.option_meta[j-2] for j in lib.idx[ix,2:]];sig=tuple(o[1] for o in opts)
    if sig not in seen:choice=(ix,opts,sig);break
   if choice is None:break
   ix,opts,sig=choice;seen.add(sig);main=[o[1] for o in opts[:len(current.features)]];pair=opts[-1][1] if self.target=='time' else 'tanh';init=deepcopy(current);init.p=np.concatenate([o[2] for o in opts])
   new=Shape6(target=self.target,kinds=main,pair=pair,center_reg=self.center_reg,weight=self.weight_power).fit(X,yt,initial=init,weights=y[:,1 if self.target=='time' else 0]);old_loss=float(np.mean((current.predict(X)-yt)**2));new_loss=float(np.mean((new.predict(X)-yt)**2))
   self.history.append({'round':round_no,'signature':list(sig),'finite_structures':len(lib.sse),'allowed_structures':int(np.sum(lib.changed<=self.edit_budget)),'changed_terms':int(lib.changed[ix]),'train_before_mse':old_loss,'train_after_mse':new_loss,'library_fit_seconds':lib.fit_report['fit_seconds']})
   self.models.append(new);current=new
  return self
 def predict(self,X,round_index=-1):return self.models[round_index].predict(X)

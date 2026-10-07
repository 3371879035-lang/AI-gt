"""Shared nonlinear19 branch learner, teacher-world matched serving intervention."""
import pathlib,json,copy
import numpy as np,torch
from paired_decoder import Model as Single,Branch
from full19_decoder import load_stage,ih,sha
from fit_metric_update import FitCovarianceMetric,full_fit_update
from model_common import threads
HERE=pathlib.Path(__file__).resolve().parent
DEFAULTS=dict(arm='learned_world',max_epochs=20,patience=5,penalty_weight=.0003)
def world_models(binding,names,coef,center,scale):
 worlds=json.loads((HERE/'world_bindings.json').read_text())[binding['fit_hash']];out=[];coverage={r:0 for r in binding['_current_fit']};current=set(coverage);query=set(binding['_current_query'])
 for w in worlds:
  tr=w['teacher_fit_idx'];hold=w['teacher_hold_idx'];assert set(tr)<=current and set(hold)<=current and not set(tr)&set(hold) and not set(tr)&query
  for r in hold:coverage[r]+=1
  ck=[];src=[]
  for e in w['entries']:
   assert sha(e['path'])==e['sha256'] and sha(e['source'])==e['source_sha256'];z=torch.load(e['path'],map_location='cpu',weights_only=True);q=e['member'];assert z['seed']==q['seed']
   expected=binding['raw_recipe']['jobs'][q['rebuilt_job']]['recipe'] if 'rebuilt_job' in q else json.loads((pathlib.Path(w['source'])/'source/product/recipe.json').read_text());assert z['recipe']==expected
   ck.append(z);src.append(pathlib.Path(e['source']).read_text('utf-8-sig'))
  out.append(Single(dict(arm='frozen'),names,w,ck,src,coef,center,scale))
 assert set(coverage.values())=={1};return out
class World:
 def __init__(self,config,names,binding,checkpoints,sources,coefficients,center,scale):
  threads();self.config=config;self.names=names;self.binding=binding;self.checkpoints=checkpoints;self.sources=sources;self.coefficients=coefficients;self.center=center;self.scale=scale;self.net=Branch(41,coefficients);self.reference=Single(config,names,binding,checkpoints,sources,coefficients,center,scale);self.worlds=world_models(binding,names,coefficients,center,scale)
 def predict(self,x,parent=None):
  predictions=[]
  for w in self.worlds:
   _,fixed=w.baseline.predict(x);z=w.features(x,w.logs(x),fixed)
   with torch.no_grad():predictions.append(self.net.forward_features(z).numpy())
  iron,_=self.reference.baseline.predict(x)
  return np.c_[iron,np.mean(predictions,axis=0)]
 def save(self,path):torch.save({**{k:v for k,v in self.__dict__.items() if k not in ['net','reference','worlds']},'state':self.net.state_dict()},path)
 @classmethod
 def load(cls,path):
  d=torch.load(path,map_location='cpu',weights_only=False);state=d.pop('state');m=cls(**d);m.net.load_state_dict(state);return m
 def diagnostics(self):return dict(shared_branch_parameters=798,three_actual_complete19_worlds=True,epoch0_is_teacher_ensemble_not_fullparent=True,teacher_trace_reused=True,parameter_norm=float(self.net.weight.detach().norm()))
def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
 threads();assert (selection_y is None)!=(selected_settings is None);c={**DEFAULTS,**{k:v for k,v in config.items() if k in DEFAULTS}};assert c['arm'] in ['frozen_world','learned_world']
 if selected_settings is not None:assert all(selected_settings[k]==c[k] for k in DEFAULTS)
 b,ck,src,coef=load_stage(config,x,query_x,names);b['_current_fit']=config['fit_idx'];b['_current_query']=config['query_idx'];p=HERE/f"{b['fold']}_{b['stage']}_fit_components.npz";assert sha(p)==json.loads((HERE/'component_hashes.json').read_text())[p.name]
 with np.load(p) as z:assert str(z['fit_hash'])==ih(config['fit_idx']);logs=z['oof_log_members'];fixed=z['oof_fixed']
 design=np.c_[x,logs];center=design.mean(0);scale=np.maximum(design.std(0),1e-5);m=World(c,list(names),b,ck,src,coef,center,scale)
 # Exact semantic replay and fixedbaseline row-excluding training components.
 lookup={r:i for i,r in enumerate(config['fit_idx'])};checklogs=np.empty_like(logs);checkfixed=np.empty_like(fixed)
 for w in m.worlds:
  loc=[lookup[r] for r in w.binding['teacher_hold_idx']];q=np.asarray(x)[loc];checklogs[loc]=w.logs(q);_,checkfixed[loc]=w.baseline.predict(q)
 assert np.allclose(checklogs,logs,rtol=0,atol=1e-10) and np.allclose(checkfixed,fixed,rtol=0,atol=1e-8)
 features=m.reference.features(x,logs,fixed);truth=torch.tensor(np.asarray(y)[:,1],dtype=torch.float64);metric=FitCovarianceMetric(features[:,:41].numpy(),np.ones((19,41),bool)) if c['arm']=='learned_world' else None
 epochs=int(c['max_epochs'] if selected_settings is None else selected_settings['epochs']);assert 0<=epochs<=20;best=float('inf');chosen=0;state=copy.deepcopy(m.net.state_dict());curves=[];stale=0
 for epoch in range(epochs+1):
  if callback:callback()
  update=full_fit_update(m.net,features,truth,metric,c['penalty_weight']) if epoch and metric is not None else None
  with torch.no_grad():risk=float(abs(m.net.forward_features(features)-truth).sum()/truth.sum())
  row=dict(epoch=epoch,OOF_fit_Time_WMAPE=risk,update=update)
  if selection_y is not None:
   value=float(abs(m.predict(query_x)[:,1]-np.asarray(selection_y)[:,1]).mean());row['inner_teacher_world_Time_MAE']=value
   if value<best-1e-8:best=value;state=copy.deepcopy(m.net.state_dict());chosen=epoch;stale=0
   else:stale+=1
  curves.append(row)
  if c['arm']=='frozen_world' or (selection_y is not None and stale>=c['patience']):break
 if selection_y is not None:m.net.load_state_dict(state)
 return dict(model=m,prediction=m.predict(query_x),train_prediction=m.predict(x),selected_settings={**c,'epochs':chosen if selection_y is not None else epochs},curves=curves,diagnostics=m.diagnostics())

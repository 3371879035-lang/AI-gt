"""Stage-bound complete W07 19-hidden decoder, full-fit covariance acceptance."""
import pathlib,json,hashlib,copy,importlib.util,sys
import numpy as np,pandas as pd,torch
from model_common import threads
from common_exp_decoder import CommonExpNet,migrate_basis,original_function
from fit_metric_update import FitCovarianceMetric,full_fit_update
HERE=pathlib.Path(__file__).resolve().parent
DEFAULTS=dict(arm='cross_hidden',max_epochs=30,patience=10,penalty_weight=.0003)
ARMS=('frozen_function','block_diagonal','cross_hidden')
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def ih(a):return hashlib.sha256(np.asarray(a,dtype='<i8').tobytes()).hexdigest()
def module(n,p):
 if n in sys.modules:
  assert pathlib.Path(sys.modules[n].__file__).resolve()==pathlib.Path(p).resolve();return sys.modules[n]
 spec=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(spec);sys.modules[n]=m;spec.loader.exec_module(m);return m
class Baseline:
 def __init__(self,binding,names):self.binding=binding;self.names=names
 def predict(self,x):
  b=self.binding;root=pathlib.Path(b['source'])
  for n,h in b['source_sha256'].items():assert sha(root/n)==h
  models=pathlib.Path(b['canonical_models']);assert sha(models.parent/'FIT.json')==b['fit_metadata_sha256'];fm=json.loads((models.parent/'FIT.json').read_text());assert fm['identity']==b['identity'] and fm['fit_labels_only'] and not fm['fitted_full_data_model_loaded'];assert sha(models/'ARTIFACT_MANIFEST.json')==fm['models_manifest_sha256']
  rt=module('_full19_actual_baseline',root/'runtime.py');frame=pd.DataFrame(np.asarray(x),columns=self.names);frame.insert(0,'sample_id',np.arange(len(frame)));p,parts=rt.predict_frame(frame,models=models,return_parts=True)
  return p[:,0],.35*parts['actual_baseline_time']-b['shift']
class Decoder(CommonExpNet):
 def forward_features(self,features):return super().forward_features(features[:,:-1])+features[:,-1]
class Full19Model:
 def __init__(self,config,names,binding,checkpoints,sources,coefficients,basis):
  threads();self.config=config;self.names=names;self.binding=binding;self.checkpoints=checkpoints;self.sources=sources;self.coefficients=coefficients;self.basis=basis
  self.net=Decoder(checkpoints,sources,names,coefficients,config['arm'],basis);self.baseline=Baseline(binding,names)
 def features(self,x):
  with torch.no_grad():hidden=self.net.features(self.net.inputs(x)).detach()
  iron,fixed=self.baseline.predict(x);return torch.cat([hidden,torch.tensor(fixed,dtype=torch.float64)[:,None]],1),iron
 def predict(self,x,parent=None):
  f,iron=self.features(x)
  with torch.no_grad():t=self.net.forward_features(f).numpy()
  out=np.c_[iron,t]
  if not np.isfinite(out).all() or (out<=0).any():raise FloatingPointError('Full19 prediction')
  return out
 def save(self,path):torch.save(dict(config=self.config,names=self.names,binding=self.binding,checkpoints=self.checkpoints,sources=self.sources,coefficients=self.coefficients,basis=self.basis,state=self.net.state_dict()),path)
 @classmethod
 def load(cls,path):
  threads();d=torch.load(path,map_location='cpu',weights_only=False);state=d.pop('state');m=cls(**d);m.net.load_state_dict(state);return m
 def diagnostics(self):
  delta=(self.net.weight-self.net.initial_weight)*self.net.train_mask
  return dict(full19_W07=True,hidden_width=self.net.weight.shape[1],active_decoder_weights=int(self.net.train_mask.sum()),offdiagonal_norm=float((delta*(1-self.net.diagonal_mask)).detach().norm()),body_gradients_enabled=False,baseline_actual_x_function=True,parent_Time_used=False,calibration_trace_reused_not_recomputed=True)
def load_stage(config,x,query_x,names):
 tr=config['fit_idx'];va=config['query_idx'];assert len(tr)==len(x) and len(va)==len(query_x) and not set(tr)&set(va)
 bs=json.loads((HERE/'bindings.json').read_text());b=bs[ih(tr)];assert b['query_hash']==ih(va) and b['calibration_fit_hash']==ih(tr)
 checkpoints=[];sources=[];coefs=[]
 for e in b['entries']:
  assert sha(e['path'])==e['sha256'] and sha(e['source'])==e['source_sha256'];z=torch.load(e['path'],map_location='cpu',weights_only=True);raw=np.asarray(x)[:,[names.index(n) for n in z['recipe']['input_features']]]
  assert np.allclose(z['center'],raw.mean(0),rtol=1e-10,atol=1e-8) and np.allclose(z['scale'],np.where(raw.std(0)>1e-8,raw.std(0),1),rtol=1e-10,atol=1e-8)
  checkpoints.append(z);sources.append(pathlib.Path(e['source']).read_text('utf-8-sig'));coefs.append(e['coefficient'])
 assert len(checkpoints)==19 and abs(sum(coefs)-.65)<1e-12
 return b,checkpoints,sources,np.asarray(coefs)
def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
 threads()
 if (selection_y is None)==(selected_settings is None):raise ValueError('selection XOR refit')
 c={**DEFAULTS,**{k:v for k,v in config.items() if k in DEFAULTS}};assert c['arm'] in ARMS
 if selected_settings is not None:assert all(c[k]==selected_settings[k] for k in DEFAULTS)
 epochs=c['max_epochs'] if selected_settings is None else selected_settings['epochs'];assert 0<=epochs<=60
 x=np.asarray(x,float);query_x=np.asarray(query_x,float);y=np.asarray(y,float);assert y.shape==(len(x),2) and np.isfinite(y).all() and (y>0).all()
 b,checkpoints,sources,coefficients=load_stage(config,x,query_x,names);init=Decoder(checkpoints,sources,names,coefficients,c['arm']);basis=migrate_basis(init,init.inputs(x));m=Full19Model(c,list(names),b,checkpoints,sources,coefficients,basis)
 features,iron=m.features(x);query_features,queryiron=m.features(query_x);truth=torch.tensor(y[:,1],dtype=torch.float64)
 with torch.no_grad():migration=float(abs(original_function(m.net,m.net.inputs(x))-(m.net.forward_features(features)-features[:,-1])).max());initial=float(abs(m.net.forward_features(features)-truth).sum()/truth.sum())
 assert migration<=1e-3
 metric=FitCovarianceMetric(features[:,:-1].numpy(),m.net.train_mask.numpy()) if c['arm']!='frozen_function' else None
 curves=[];best=float('inf');beststate=copy.deepcopy(m.net.state_dict());chosen=0;stale=0
 for epoch in range(int(epochs)+1):
  if callback:callback()
  update=full_fit_update(m.net,features,truth,metric,c['penalty_weight']) if epoch and metric is not None else None
  with torch.no_grad():risk=float(abs(m.net.forward_features(features)-truth).sum()/truth.sum())
  row=dict(epoch=epoch,fit_Time_WMAPE=risk,update=update)
  if selection_y is not None:
   with torch.no_grad():value=float(abs(m.net.forward_features(query_features).numpy()-np.asarray(selection_y)[:,1]).mean())
   row['inner_Time_MAE']=value
   if value<best-1e-8:best=value;chosen=epoch;beststate=copy.deepcopy(m.net.state_dict());stale=0
   else:stale+=1
  curves.append(row)
  if c['arm']=='frozen_function' or (selection_y is not None and stale>=c['patience']):break
 if selection_y is not None:m.net.load_state_dict(beststate)
 settings={**c,'epochs':chosen if selection_y is not None else int(epochs),'full19_W07':True,'outer_labels_used':False}
 return dict(model=m,prediction=m.predict(query_x),train_prediction=m.predict(x),selected_settings=settings,curves=curves,diagnostics={**m.diagnostics(),'initial_full19_fit_Time_WMAPE':initial,'migration_max_abs':migration,'fit_rows_sha256':ih(config['fit_idx']),'query_rows_sha256':ih(config['query_idx']),'metric_rebuilt_from_current_fit':True})

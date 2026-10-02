"""Paired supervision-boundary causal model; semantic log slots, no hidden alignment."""
import pathlib,json,copy,types
import numpy as np,torch
from torch import nn
from full19_decoder import load_stage,Baseline,ih,sha
from model_common import threads
from fit_metric_update import FitCovarianceMetric,full_fit_update
HERE=pathlib.Path(__file__).resolve().parent
DEFAULTS=dict(arm='oof',max_epochs=20,patience=5,penalty_weight=.0003)
class Branch(nn.Module):
 def __init__(self,width,coeff):
  super().__init__();self.width=width;self.weight=nn.Parameter(torch.zeros((19,width),dtype=torch.float64));self.bias=nn.Parameter(torch.zeros(19,dtype=torch.float64));self.register_buffer('initial_weight',self.weight.detach().clone());self.register_buffer('initial_bias',self.bias.detach().clone());self.register_buffer('coeff',torch.tensor(coeff,dtype=torch.float64))
 def forward_features(self,z):return ((z[:,self.width:self.width+19]+z[:,:self.width]@self.weight.T+self.bias).clamp(-25,25).exp()*self.coeff).sum(1)+z[:,-1]
 def displacement_penalty(self):return (self.weight.square().sum()+self.bias.square().sum())/19
class Model:
 def __init__(self,config,names,binding,checkpoints,sources,coefficients,center,scale):
  threads();self.config=config;self.names=names;self.binding=binding;self.checkpoints=checkpoints;self.sources=sources;self.coefficients=coefficients;self.center=center;self.scale=scale;self.net=Branch(41,coefficients);self.baseline=Baseline(binding,names);self.experts=[]
  for c,s in zip(checkpoints,sources):
   m=types.ModuleType('_semantic_bound_body');exec(compile(s,'<semantic_bound_body>','exec'),m.__dict__);p=m.validate_recipe(c['recipe']);e=m._model(len(p['input_features']),np.ones((2,2)),[1],p,c['seed']);e.load_state_dict(c['state_dict']);e.eval();self.experts.append(e)
 def logs(self,x):
  values=[]
  for e,c in zip(self.experts,self.checkpoints):
   cols=[self.names.index(n) for n in c['recipe']['input_features']];a=(np.asarray(x)[:,cols]-np.asarray(c['center']))/np.asarray(c['scale'])
   with torch.no_grad():
    v=torch.cat([e(torch.tensor(a[i:i+256],dtype=torch.float32)) for i in range(0,len(a),256)],0);v=v[:,:,1] if v.ndim==3 else v;values.append(v[:,0].numpy())
  return np.log(np.column_stack(values).astype(np.float64))
 def features(self,x,logs,fixed):
  design=np.c_[x,logs];design=(design-self.center)/self.scale
  return torch.tensor(np.c_[design,logs,fixed],dtype=torch.float64)
 def predict(self,x,parent=None):
  iron,fixed=self.baseline.predict(x);z=self.features(x,self.logs(x),fixed)
  with torch.no_grad():t=self.net.forward_features(z).numpy()
  return np.c_[iron,t]
 def save(self,path):torch.save({**{k:v for k,v in self.__dict__.items() if k not in ['net','baseline','experts']},'state':self.net.state_dict()},path)
 @classmethod
 def load(cls,path):
  d=torch.load(path,map_location='cpu',weights_only=False);state=d.pop('state');m=cls(**d);m.net.load_state_dict(state);return m
 def diagnostics(self):return dict(parameter_norm=float(self.net.weight.detach().norm()),full19=True,raw_log_design_width=41,hidden_neuron_alignment=False,baseline_actual_x_function=True)
def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
 threads();assert (selection_y is None)!=(selected_settings is None);c={**DEFAULTS,**{k:v for k,v in config.items() if k in DEFAULTS}};assert c['arm'] in ['frozen','in_fit','oof']
 if selected_settings is not None:assert all(c[k]==selected_settings[k] for k in DEFAULTS)
 b,ck,src,coef=load_stage(config,x,query_x,names);p=HERE/f"{b['fold']}_{b['stage']}_fit_components.npz"
 assert sha(p)==json.loads((HERE/'component_hashes.json').read_text())[p.name]
 with np.load(p,allow_pickle=False) as data:
  assert str(data['fit_hash'])==ih(config['fit_idx']);honest=data['oof_log_members'];infit=data['in_fit_log_members'];fixed=data['oof_fixed'] if c['arm']=='oof' else data['in_fit_fixed'];logs=honest if c['arm']=='oof' else infit
 # Common scaler in both arms: fit-only raw measurements and honest semantic log values.
 design=np.c_[x,honest];center=design.mean(0);scale=np.maximum(design.std(0),1e-5);m=Model(c,list(names),b,ck,src,coef,center,scale);features=m.features(x,logs,fixed);truth=torch.tensor(np.asarray(y)[:,1],dtype=torch.float64)
 # Exact slot replay also binds values to the supplied fit X, not just row hashes.
 assert np.allclose(m.logs(x),infit,rtol=0,atol=1e-10)
 metric=FitCovarianceMetric(features[:,:41].numpy(),np.ones((19,41),bool)) if c['arm']!='frozen' else None
 epochs=int(c['max_epochs'] if selected_settings is None else selected_settings['epochs']);assert 0<=epochs<=30
 best=float('inf');state=copy.deepcopy(m.net.state_dict());chosen=0;stale=0;curves=[]
 for epoch in range(epochs+1):
  if callback:callback()
  update=full_fit_update(m.net,features,truth,metric,c['penalty_weight']) if epoch and metric is not None else None
  with torch.no_grad():fitrisk=float(abs(m.net.forward_features(features)-truth).sum()/truth.sum())
  row=dict(epoch=epoch,fit_teacher_Time_WMAPE=fitrisk,update=update,teacher_boundary=c['arm'])
  if selection_y is not None:
   err=float(abs(m.predict(query_x)[:,1]-np.asarray(selection_y)[:,1]).mean());row['inner_Time_MAE']=err
   if err<best-1e-8:best=err;state=copy.deepcopy(m.net.state_dict());chosen=epoch;stale=0
   else:stale+=1
  curves.append(row)
  if c['arm']=='frozen' or (selection_y is not None and stale>=c['patience']):break
 if selection_y is not None:m.net.load_state_dict(state)
 return dict(model=m,prediction=m.predict(query_x),train_prediction=m.predict(x),selected_settings={**c,'epochs':chosen if selection_y is not None else epochs},curves=curves,diagnostics={**m.diagnostics(),'fit_hash':ih(config['fit_idx']),'query_hash':ih(config['query_idx']),'components_sha256':sha(p),'scaler_same_honest_fit_rule_both_arms':True})

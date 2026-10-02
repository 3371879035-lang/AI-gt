"""Function-preserving full-hidden common multi-exponential Time decoder.

Bodies frozen in every arm. Old readout coefficients migrate once into a single
block-diagonal common decoder; cross_hidden opens genuine hidden->other-logbranch
paths. No parent Time, prediction coupling network, compression or teacher loss.
"""
import copy,types
import numpy as np
import torch
from torch import nn
from model_common import threads
from warm_scope import load_verified

DEFAULTS=dict(arm='cross_hidden',required_expert_count=13,max_epochs=60,
 patience=25,batch_size=128,learning_rate=.0003,weight_decay=.0003)
ARMS=('frozen_function','block_diagonal','cross_hidden')

class CommonExpNet(nn.Module):
 def __init__(self,checkpoints,sources,names,coefficients,arm,basis=None):
  super().__init__();self.arm=arm;self.experts=nn.ModuleList();self.columns=[];self.centers=[];self.scales=[];self.widths=[]
  for checkpoint,source in zip(checkpoints,sources):
   scope=types.ModuleType('_sealed_common_exp_body');exec(compile(source,'<sealed_common_exp_body>','exec'),scope.__dict__)
   recipe=scope.validate_recipe(checkpoint['recipe']);cols=[list(names).index(n) for n in recipe['input_features']]
   expert=scope._model(len(cols),np.ones((2,2)),[1],recipe,checkpoint['seed']);expert.load_state_dict(checkpoint['state_dict'])
   for parameter in expert.parameters():parameter.requires_grad_(False)
   self.experts.append(expert);self.columns.append(cols);self.centers.append(np.asarray(checkpoint['center'],float));self.scales.append(np.asarray(checkpoint['scale'],float))
   weight=expert.median_head.weight
   self.widths.append(int(weight.numel()))
  self.register_buffer('coefficients',torch.tensor(coefficients,dtype=torch.float64))
  if basis is not None:self.install(basis)
 def inputs(self,x):return [torch.tensor((np.asarray(x,float)[:,cols]-c)/s,dtype=torch.float32) for cols,c,s in zip(self.columns,self.centers,self.scales)]
 def hidden(self,inputs):
  # Frozen bodies only. No old forward/median-head call from decoder paths.
  return torch.cat([e.backbone(q).reshape(len(q),-1).double() for e,q in zip(self.experts,inputs)],1)
 def install(self,basis):
  for name in ('hidden_center','hidden_scale','initial_weight','initial_bias','diagonal_mask'):
   self.register_buffer(name,torch.tensor(basis[name],dtype=torch.float64))
  mask=np.zeros_like(basis['diagonal_mask']) if self.arm=='frozen_function' else (basis['diagonal_mask'] if self.arm=='block_diagonal' else np.ones_like(basis['diagonal_mask']))
  self.register_buffer('train_mask',torch.tensor(mask,dtype=torch.float64))
  self.weight=nn.Parameter(self.initial_weight.clone(),requires_grad=self.arm!='frozen_function')
  self.bias=nn.Parameter(self.initial_bias.clone(),requires_grad=self.arm!='frozen_function')
 def features(self,inputs):return (self.hidden(inputs)-self.hidden_center)/self.hidden_scale
 def logbranches(self,features):
  effective=self.initial_weight+(self.weight-self.initial_weight)*self.train_mask
  return features@effective.T+self.bias
 def forward_features(self,features):return (self.logbranches(features).clamp(-25,25).exp()*self.coefficients).sum(1)
 def forward(self,inputs):return self.forward_features(self.features(inputs))
 def displacement_penalty(self):return (((self.weight-self.initial_weight)*self.train_mask).square().sum()+(self.bias-self.initial_bias).square().sum())/len(self.experts)

def migrate_basis(net,inputs):
 net.eval()
 with torch.no_grad():h=net.hidden(inputs).numpy()
 center=h.mean(0);scale=np.maximum(h.std(0),.01);total=h.shape[1];k=len(net.experts)
 weight=np.zeros((k,total));bias=np.zeros(k);mask=np.zeros_like(weight);start=0
 for i,(expert,width) in enumerate(zip(net.experts,net.widths)):
  raw=expert.median_head.weight.detach().numpy()
  if raw.ndim==3:
   if raw.shape[-1]!=1:raise ValueError('Time additive head width')
   effective=raw.reshape(-1)/np.sqrt(raw.shape[0])
  elif raw.ndim==2:
   if raw.shape[0]!=1:raise ValueError('Time dense head width')
   effective=raw.reshape(-1)
  else:raise ValueError('Unsupported frozen head geometry')
  stop=start+width;weight[i,start:stop]=effective*scale[start:stop]
  bias[i]=float(expert.log_center.item()+expert.median_head.bias.detach().double().item())+effective@center[start:stop]
  mask[i,start:stop]=1.;start=stop
 return dict(hidden_center=center,hidden_scale=scale,initial_weight=weight,initial_bias=bias,diagonal_mask=mask)

def original_function(net,inputs):
 # Engineering init diagnostic only; training targets are actual fit Time.
 with torch.no_grad():
  values=[]
  for expert,q in zip(net.experts,inputs):
   output=expert(q);values.append((output[:,:,1] if output.ndim==3 else output).double())
  return (torch.cat(values,1)*net.coefficients).sum(1)

class CommonExpModel:
 def __init__(self,config,names,checkpoints,sources,coefficients,provenance,basis):
  self.config=dict(config);self.names=list(names);self.checkpoints=checkpoints;self.sources=sources
  self.coefficients=coefficients;self.provenance=provenance;self.basis=basis
  self.net=CommonExpNet(checkpoints,sources,names,coefficients,config['arm'],basis)
 def raw_time(self,x):
  self.net.eval();output=[]
  with torch.no_grad():
   for start in range(0,len(x),128):output.append(self.net(self.net.inputs(np.asarray(x,float)[start:start+128])).numpy())
  return np.concatenate(output)
 def predict(self,x,parent):
  parent=np.asarray(parent,float)
  if parent.shape!=(len(x),2) or not np.isfinite(parent).all():raise ValueError('Matching Iron parent required')
  p=parent.copy();p[:,1]=self.raw_time(x)
  if not np.isfinite(p).all() or (p[:,1]<=0).any():raise FloatingPointError('Invalid full Time function')
  return p
 def diagnostics(self):
  with torch.no_grad():
   delta=(self.net.weight-self.net.initial_weight)*self.net.train_mask
   offdiag=delta*(1-self.net.diagonal_mask)
   return dict(stored_expert_count=len(self.checkpoints),full19_W07=False,hidden_width=int(self.net.weight.shape[1]),
    full_hidden_no_rank_compression=True,old_heads_called_by_prediction=False,parent_Time_used=False,
    frozen_bodies=True,old_head_parameters_migrated_at_initialization=True,
    offdiagonal_logbranch_weight_norm=float(offdiag.norm()),diagonal_logbranch_weight_displacement=float((delta*self.net.diagonal_mask).norm()),
    body_gradient_enabled=False,active_decoder_weights=int(self.net.train_mask.sum()),bias_parameters=len(self.checkpoints),
    init_coefficients_fixed=True)
 def save(self,path):torch.save({**{k:v for k,v in self.__dict__.items() if k!='net'},'state':self.net.state_dict()},path)
 @classmethod
 def load(cls,path):
  threads();d=torch.load(path,map_location='cpu',weights_only=False);state=d.pop('state');model=cls(**d);model.net.load_state_dict(state);return model

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
 threads()
 if (selection_y is None)==(selected_settings is None):raise ValueError('Inner selection XOR frozen refit')
 if set(config)-set(DEFAULTS)-{'warm_entries','fit_idx','query_idx'}:raise ValueError('Unknown config')
 c={**DEFAULTS,**{k:v for k,v in config.items() if k in DEFAULTS}}
 if c['arm'] not in ARMS:raise ValueError('Unknown full-exp arm')
 if selected_settings is not None and any(selected_settings[k]!=c[k] for k in DEFAULTS):raise ValueError('Mechanism changed')
 epochs=int(c['max_epochs'] if selected_settings is None else selected_settings['epochs'])
 if not 1<=epochs<=150:raise ValueError('Positive bounded epoch prefix')
 x=np.asarray(x,float);y=np.asarray(y,float);query_x=np.asarray(query_x,float)
 if len(x)<12 or y.shape!=(len(x),2) or not all(np.isfinite(v).all() for v in (x,y,query_x)) or (y<=0).any():raise ValueError('Official fit domain')
 if selection_y is not None:
  selection_y=np.asarray(selection_y,float)
  if selection_y.shape!=(len(query_x),2) or not np.isfinite(selection_y).all() or (selection_y<=0).any():raise ValueError('Inner labels')
 checkpoints,sources,coefficients,provenance=load_verified({**config,**c},x,query_x,names)
 torch.manual_seed(int(seed));initial=CommonExpNet(checkpoints,sources,names,coefficients,c['arm'])
 basis=migrate_basis(initial,initial.inputs(x))
 model=CommonExpModel(c,names,checkpoints,sources,coefficients,provenance,basis);model.net.eval()
 with torch.no_grad():
  inputs=model.net.inputs(x);features=model.net.features(inputs).detach()
  query_features=model.net.features(model.net.inputs(query_x)).detach()
  old=original_function(model.net,inputs);new=model.net.forward_features(features)
  mismatch=float((old-new).abs().max());initial_fit_risk=float((new-torch.tensor(y[:,1])).abs().sum()/y[:,1].sum())
 if mismatch>1e-3:raise AssertionError('Function migration failed 0.001 physical absolute tolerance')
 truth=torch.tensor(y[:,1],dtype=torch.float64);loss_scale=float(y[:,1].mean());params=[p for p in model.net.parameters() if p.requires_grad]
 opt=torch.optim.AdamW(params,lr=c['learning_rate'],weight_decay=0.) if params else None
 best=float('inf');state=None;chosen=1;stale=0;curves=[];rng=np.random.default_rng(seed)
 for epoch in range(1,epochs+1):
  if callback:callback()
  if opt is not None:
   for start in range(0,len(x),int(c['batch_size'])):
    if start==0:order=rng.permutation(len(x))
    if callback:callback()
    ix=order[start:start+int(c['batch_size'])];opt.zero_grad()
    pred=model.net.forward_features(features[ix]);risk=(pred-truth[ix]).abs().mean()/loss_scale
    objective=risk+c['weight_decay']*model.net.displacement_penalty()
    if not torch.isfinite(objective):raise FloatingPointError('Complete exp objective')
    objective.backward();nn.utils.clip_grad_norm_(params,5.);opt.step()
  with torch.no_grad():
   fit_risk=float((model.net.forward_features(features)-truth).abs().sum()/truth.sum())
  row=dict(epoch=epoch,fit_physical_Time_WMAPE_objective=fit_risk,decoder_displacement_penalty=float(model.net.displacement_penalty().detach()))
  if epoch==1:row.update(initial_complete13_function_fit_Time_WMAPE=initial_fit_risk,function_migration_fit_max_absolute_error=mismatch,
    migration_tolerance_physical=1e-3,fit_only_hidden_statistics=True,original_heads_are_initialization_parameters_not_fit_targets=True)
  if selection_y is not None:
   with torch.no_grad():value=float(abs(model.net.forward_features(query_features).numpy()-selection_y[:,1]).mean())
   row['inner_Time_MAE']=value
   if value<best-1e-8:best=value;state=copy.deepcopy(model.net.state_dict());chosen=epoch;stale=0
   else:stale+=1
  curves.append(row)
  if c['arm']=='frozen_function' or (selection_y is not None and stale>=c['patience']):break
 if state is not None:model.net.load_state_dict(state)
 settings={**c,'epochs':chosen if selection_y is not None else len(curves),'stored_expert_count':len(checkpoints),'full19_W07':False,
  'frozen_bodies':True,'parent_Time_used':False,'query_labels_used_for_fit':False,'official_scores_used':False,'target_order':['Iron','Time']}
 diagnostics={**model.diagnostics(),'initial_function_migration_fit_max_absolute_error':mismatch,'initial_complete13_function_fit_Time_WMAPE':initial_fit_risk}
 return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),selected_settings=settings,diagnostics=diagnostics,curves=curves)

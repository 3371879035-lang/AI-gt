"""Fit-label-clamped joint PC vs free-consistency controls, with legal warm latents.

No query label is an inference input. Correct/permuted label energy phases only
occur on the current training minibatch. This original mechanism is not RL or
an external pretrained model. Warm features bind strictly to supplied fit IDs.
"""
from pathlib import Path
import copy,json
import joblib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from model_common import Preprocessor,threads
from partition_attention import TokenBlock
from member_objective import JointNetwork,_validate_scope,_verified

DEFAULTS=dict(backbone='field_attention',target_mode='direct',label_clamped=True,width=32,
 n_bins=4,pc_steps=3,pc_lr=.15,phase_steps=2,phase_weight=.05,lr=.001,
 weight_decay=.001,batch_size=128,max_epochs=160,patience=25)

class FeatureBuilder:
 def __init__(self,config,x,names,seed):
  self.names=list(names);self.seed=seed;self.warm=config['backbone']=='warm_latents'
  self.checkpoints=[];self.sources=[];self.coefficients=[]
  if self.warm:
   entries=config['warm_entries'];_validate_scope(config,entries,len(x),len(config['query_idx']))
   for e in entries:
    _verified(e,'checkpoint');self.checkpoints.append(torch.load(e['checkpoint_path'],map_location='cpu',weights_only=True))
    self.sources.append(_verified(e,'source').decode('utf-8-sig'));self.coefficients.append(float(e['coefficient']))
   self.construct_warm();raw=self.raw_warm(x)
   self.center=raw.mean(0);self.scale=np.maximum(raw.std(0),1e-4);self.output_dim=raw.shape[1]
  else:self.prep=Preprocessor(x,names,config['n_bins']);self.output_dim=self.prep.output_dim
 def construct_warm(self):
  self.network=JointNetwork(self.checkpoints,self.sources,self.names,self.coefficients,self.seed,True).eval()
  for p in self.network.parameters():p.requires_grad_(False)
 def raw_warm(self,x):
  self.network.eval();values=[]
  with torch.no_grad():
   ins=self.network.inputs(np.asarray(x,float))
   for expert,inp in zip(self.network.experts,ins):values.append(expert.backbone(inp).reshape(len(x),-1))
   values.append(self.network.values(ins))
  return torch.cat(values,1).numpy()
 def transform(self,x):
  if not self.warm:return self.prep.transform(x)
  return np.clip((self.raw_warm(x)-self.center)/self.scale,-8,8).astype('float32')
 def export(self):
  if self.warm:return dict(warm=True,names=self.names,seed=self.seed,checkpoints=self.checkpoints,sources=self.sources,
                          coefficients=self.coefficients,center=self.center,scale=self.scale,output_dim=self.output_dim)
  return dict(warm=False,names=self.names,seed=self.seed,prep=self.prep.__dict__,output_dim=self.output_dim)
 @classmethod
 def restore(cls,state):
  obj=cls.__new__(cls);obj.__dict__.update(state)
  if obj.warm:obj.construct_warm()
  else:p=Preprocessor.__new__(Preprocessor);p.__dict__.update(state['prep']);obj.prep=p
  return obj

class EnergyNet(nn.Module):
 def __init__(self,din,c,targets):
  super().__init__();self.config=c;w=c['width'];self.targets=targets
  if c['backbone']=='field_attention':
   g=c['n_bins']+1;self.group_width=g
   self.maps=nn.ModuleList([nn.Linear(g,w) for _ in range(21)])
   self.category=nn.Linear(din-21*g,w);self.ids=nn.Parameter(torch.randn(1,23,w)*.02)
   self.cls=nn.Parameter(torch.zeros(1,1,w));self.blocks=nn.ModuleList([TokenBlock(w,2) for _ in range(2)])
  elif c['backbone'] in ('mlp','warm_latents'):
   self.body=nn.Sequential(nn.Linear(din,w),nn.GELU(),nn.Linear(w,w),nn.GELU())
  else:raise ValueError('Unknown representation')
  self.head=nn.Linear(w,targets);self.decoder=nn.Sequential(nn.Linear(w,w),nn.Tanh(),nn.Linear(w,targets))
  if c['target_mode']=='time_residual':
   nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
   nn.init.zeros_(self.decoder[-1].weight);nn.init.zeros_(self.decoder[-1].bias)
 def representation(self,x):
  if self.config['backbone']!='field_attention':return 2*torch.tanh(self.body(x)/2)
  g=self.group_width;t=torch.stack([m(x[:,i*g:(i+1)*g]) for i,m in enumerate(self.maps)]+[self.category(x[:,21*g:])],1)
  t=torch.cat((self.cls.expand(len(x),-1,-1),t),1)+self.ids
  for b in self.blocks:t=b(t)
  return 2*torch.tanh(t[:,0]/2)
 def energy(self,z,t,a):return .5*(z-a).square().mean(1)+(t-self.decoder(z)).square().mean(1)
 def free_phase(self,x,steps=None,training_graph=False):
  a=self.representation(x);z=a;t=self.head(a);initial=t
  if not training_graph:a=a.detach();z=z.detach().requires_grad_(True);t=t.detach().requires_grad_(True)
  trace=[]
  for _ in range(int(self.config['pc_steps'] if steps is None else steps)):
   e=self.energy(z,t,a);trace.append(e)
   gz,gt=torch.autograd.grad(e.sum(),(z,t),create_graph=training_graph)
   z=z-self.config['pc_lr']*gz;t=t-self.config['pc_lr']*gt
  trace.append(self.energy(z,t,a))
  return t,dict(a=a,z=z,initial=initial,energy=trace)
 def clamped_phase(self,a,truth):
  # Labels cannot vary during this phase; only latent state receives updates.
  t=truth.detach();z=a
  for _ in range(self.config['phase_steps']):
   e=self.energy(z,t,a);gz=torch.autograd.grad(e.sum(),z,create_graph=True)[0]
   z=z-self.config['pc_lr']*gz
  return self.energy(z,t,a)
 def training_loss(self,x,truth,weights,permutation):
  p,t=self.free_phase(x,training_graph=True)
  loss=((p-truth).abs()*weights).mean()+.2*((t['initial']-truth).abs()*weights).mean()
  detail=dict(free_energy=float(t['energy'][-1].detach().mean()))
  if self.config['label_clamped']:
   positive=self.clamped_phase(t['a'],truth);wrong=self.clamped_phase(t['a'],truth[permutation])
   # Negative free states are detached, while energy parameters still learn.
   negative=self.energy(t['z'].detach(),p.detach(),t['a'])
   phase=(positive-negative).clamp_min(0).mean()+F.softplus(positive-wrong).mean()
   detail.update(clamped_energy=float(positive.detach().mean()),wrong_pair_energy=float(wrong.detach().mean()),phase_objective=float(phase.detach()))
  else:phase=t['energy'][-1].mean();detail['phase_objective']=float(phase.detach())
  return loss+self.config['phase_weight']*phase,detail

class ClampedModel:
 def __init__(self,net,c,builder,yc,ys):self.net=net;self.config=c;self.builder=builder;self.yc=yc;self.ys=ys
 def normalized(self,x,steps=3,diagnostics=False):
  self.net.eval();tx=self.builder.transform(x);out=[];traces=[]
  with torch.enable_grad():
   for start in range(0,len(tx),128):
    p,t=self.net.free_phase(torch.from_numpy(tx[start:start+128]),steps=steps)
    out.append(p.detach().numpy())
    if diagnostics:traces.append(t['energy'])
  return np.concatenate(out),traces
 def predict(self,x,parent=None):return self.predict_with_steps(x,parent,steps=self.config['pc_steps'])[0]
 def predict_with_steps(self,x,parent=None,steps=3,diagnostics=False):
  p,trace=self.normalized(x,steps,diagnostics);p=p*self.ys+self.yc
  if self.config['target_mode']=='time_residual':
   if parent is None or np.asarray(parent).shape!=(len(x),2):raise ValueError('Matching Nx2 parent required')
   out=np.asarray(parent,float).copy();out[:,1]+=p[:,0]
  else:out=p
  energy=[float(torch.cat([seq[k].detach() for seq in trace]).mean()) for k in range(len(trace[0]))] if trace else []
  return out,energy
 def save(self,path):
  joblib.dump(dict(schema='label_clamped_pc_v1',config=self.config,builder=self.builder.export(),yc=self.yc,ys=self.ys,
                   weights={k:v.detach().numpy() for k,v in self.net.state_dict().items()}),path)
 @classmethod
 def load(cls,path):
  v=joblib.load(path)
  if v['schema']!='label_clamped_pc_v1':raise ValueError('Wrong schema')
  builder=FeatureBuilder.restore(v['builder']);net=EnergyNet(builder.output_dim,v['config'],len(v['yc']))
  net.load_state_dict({k:torch.from_numpy(t) for k,t in v['weights'].items()})
  return cls(net,v['config'],builder,v['yc'],v['ys'])

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
 threads()
 if (selection_y is None)==(selected_settings is None):raise ValueError('Inner selection labels OR fixed settings, never both')
 x=np.asarray(x,float);y=np.asarray(y,float);query_x=np.asarray(query_x,float)
 if y.shape!=(len(x),2) or not np.isfinite(y).all():raise ValueError('Bad fit targets')
 c={**DEFAULTS,**config}
 if selected_settings is not None:
  for k in DEFAULTS:
   if k in selected_settings:c[k]=selected_settings[k]
 epochs=c['max_epochs'] if selected_settings is None else int(selected_settings['epochs'])
 if not 0<=epochs<=200:raise ValueError('Frozen epoch budget outside bounds')
 residual=c['target_mode']=='time_residual'
 if c['target_mode'] not in ('direct','time_residual'):raise ValueError('Unknown target origin')
 if residual:
  if np.asarray(parent).shape!=y.shape:raise ValueError('Fit OOF parent missing')
  target=(y[:,1]-parent[:,1])[:,None];yc=np.zeros(1);ys=np.maximum(target.std(0),1e-3)
 else:target=y;yc=np.median(y,0);ys=np.maximum(y.std(0),1e-3)
 builder=FeatureBuilder(c,x,names,seed);torch.manual_seed(seed);rng=np.random.default_rng(seed)
 tx=torch.from_numpy(builder.transform(x));ty=torch.from_numpy(((target-yc)/ys).astype('float32'))
 weights=ys/np.maximum(np.abs(y[:,[1]] if residual else y).mean(0),1e-6);weights/=weights.mean();tw=torch.tensor(weights,dtype=torch.float32)
 net=EnergyNet(builder.output_dim,c,len(yc));clean={k:c[k] for k in DEFAULTS};model=ClampedModel(net,clean,builder,yc,ys)
 opt=torch.optim.AdamW(net.parameters(),lr=c['lr'],weight_decay=c['weight_decay']);curves=[];best=float('inf');state=None;best_epoch=0;stale=0
 if selection_y is not None:
  selection_y=np.asarray(selection_y,float)
  if selection_y.shape!=(len(query_x),2) or not np.isfinite(selection_y).all():raise ValueError('Bad inner labels')
  if residual:
   value=np.abs(model.predict(query_x,query_parent)-selection_y).sum(0)/np.abs(selection_y).sum(0)
   best=float(value.mean());state=copy.deepcopy(net.state_dict());curves.append(dict(epoch=0,selection_wmape=best,initial_parent_unchanged=True))
 for epoch in range(1,epochs+1):
  if callback:callback()
  net.train();order=rng.permutation(len(x));losses=[];details=[]
  for start in range(0,len(x),c['batch_size']):
   ix=order[start:start+c['batch_size']];perm=(torch.arange(len(ix))+int(rng.integers(1,max(len(ix),2))))%len(ix)
   opt.zero_grad();loss,detail=net.training_loss(tx[ix],ty[ix],tw,perm)
   if not torch.isfinite(loss):raise FloatingPointError('Nonfinite clamped objective')
   loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();losses.append(float(loss.detach()));details.append(detail)
  row=dict(epoch=epoch,training_objective=float(np.mean(losses)),**{k:float(np.mean([d[k] for d in details])) for k in details[0]})
  if selection_y is not None:
   p=model.predict(query_x,query_parent);value=float((np.abs(p-selection_y).sum(0)/np.abs(selection_y).sum(0)).mean());row['selection_wmape']=value
   if value<best-1e-7:best=value;best_epoch=epoch;state=copy.deepcopy(net.state_dict());stale=0
   else:stale+=1
  curves.append(row)
  if selection_y is not None and stale>=c['patience']:break
 if state is not None:net.load_state_dict(state)
 settings={**clean,'epochs':best_epoch if selection_y is not None else epochs}
 settings.update(target_order=['Iron','Time'],parent_used=residual,fit_local_preprocessing=True,query_labels_for_energy=False,
  fit_label_clamped_energy=bool(c['label_clamped']),warm_expert_count=len(builder.checkpoints),warm_bodies_frozen=builder.warm,
  architecture_inspired_not_exact_paper_reproduction=True)
 return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),selected_settings=settings,curves=curves)

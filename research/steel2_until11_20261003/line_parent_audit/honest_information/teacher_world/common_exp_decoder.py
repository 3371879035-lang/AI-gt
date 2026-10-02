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


"""Fit-only learned sparse projection and hard-graph refit.

The architecture is a continuous gated projection over all raw input columns.
Gates are learned on a disjoint inner B split, then hardened to top-k links per
latent channel. Supernet weights are discarded before a fresh hard-graph fit.
No query/outer labels are accepted by this module.
"""
from __future__ import annotations
import copy, hashlib, json, random
from pathlib import Path
from typing import Any
import numpy as np

CHANNELS=12
TOP_K=4
CORR_SCALE=0.05

def canon(x:Any)->str:return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False)
def sha_file(p:Path)->str:return hashlib.sha256(p.read_bytes()).hexdigest()
def spec_id(spec:dict)->str:return hashlib.sha256(canon(spec).encode()).hexdigest()

def fit_stats(x):
 x=np.asarray(x,np.float64); lo,hi=np.quantile(x,[.005,.995],axis=0); z=np.clip(np.nan_to_num(x),lo,hi); return {'lo':lo.tolist(),'hi':hi.tolist(),'mu':z.mean(0).tolist(),'sd':np.maximum(z.std(0),1e-5).tolist()}
def transform(x,s):
 x=np.asarray(x,np.float64); return ((np.clip(np.nan_to_num(x),s['lo'],s['hi'])-s['mu'])/s['sd']).astype(np.float32)
def wmape_torch(pred,y):
 import torch
 den=torch.clamp(torch.abs(y).sum(0),min=1e-6); return torch.abs(pred-y).sum(0)/den
def model_factory(spec,n_inputs,mask=None,device='cpu'):
 import torch
 from torch import nn
 c=int(spec.get('channels',CHANNELS)); width=int(spec.get('head_width',64))
 class Net(nn.Module):
  def __init__(self):
   super().__init__(); self.W=nn.Parameter(torch.empty(n_inputs,c)); self.alpha=nn.Parameter(torch.zeros(n_inputs,c)); self.b=nn.Parameter(torch.zeros(c)); self.head=nn.Sequential(nn.Linear(2*c,width),nn.SiLU(),nn.Linear(width,2))
   nn.init.xavier_uniform_(self.W); nn.init.zeros_(self.alpha); nn.init.zeros_(self.b)
   if spec.get('alpha_init') is not None:
    z=torch.as_tensor(spec['alpha_init'],dtype=self.alpha.dtype)
    if tuple(z.shape)!=tuple(self.alpha.shape): raise ValueError('alpha_init shape')
    with torch.no_grad(): self.alpha.copy_(z)
   # A zero final residual head is an exact parent identity at initialization.
   nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
  def forward(self,x,hard=False):
   g=torch.sigmoid(self.alpha)
   if hard and mask is not None: g=g*torch.as_tensor(mask,dtype=x.dtype,device=x.device)
   h=torch.tanh(x @ (self.W*g) + self.b); z=torch.cat([h,h*h],1); return self.head(z)
 return Net().to(device)
def make_mask(alpha,top_k=TOP_K):
 a=np.asarray(alpha,float); mask=np.zeros_like(a,dtype=np.float32); k=min(int(top_k),a.shape[0])
 for j in range(a.shape[1]):
  idx=np.argsort(-np.abs(a[:,j]),kind='stable')[:k]; mask[idx,j]=1.
 return mask

def _rng_state():
 import torch
 return {'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,'numpy':np.random.get_state(),'python':random.getstate()}
def _train(net,opt,x,y,steps,hard=False,curve=None):
 import torch
 net.train(); curve=curve if curve is not None else []
 for _ in range(int(steps)):
  opt.zero_grad(set_to_none=True); corr=CORR_SCALE*torch.tanh(net(x,hard)); pred=y.new_tensor(1.0)*torch.exp(torch.clamp(torch.log(torch.clamp(x[:, :2],min=1e-5)) if False else torch.zeros_like(y),-3,3))
  # Caller supplies residual target in y and parent log prediction as x_parent.
  # `net` receives feature x; the residual objective is formed outside this helper.
  loss=pred.mean()*0
  raise RuntimeError('use train_phase; helper intentionally unreachable')

def train_phase(net,opt,features,parent_log,target,steps,hard=False,curve=None):
 import torch
 curve=[]; net.train()
 for _ in range(int(steps)):
  opt.zero_grad(set_to_none=True); corr=CORR_SCALE*torch.tanh(net(features,hard)); pred=torch.exp(torch.clamp(parent_log+corr,-3,8)); loss=wmape_torch(pred,target).mean(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),3.0); opt.step(); curve.append(float(loss.detach().cpu()))
 return curve

def train_candidate(spec,xtr,ytr,xhold,parent_hold,seed,out_dir,steps_a=60,steps_b=60,steps_hard=120):
 import torch
 out_dir=Path(out_dir); out_dir.mkdir(parents=True,exist_ok=True); torch.set_num_threads(2); np.random.seed(seed); random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed) if torch.cuda.is_available() else None
 dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); n=len(xtr); split=max(1,n//2); rng=np.random.default_rng(seed); perm=rng.permutation(n); ia,ib=perm[:split],perm[split:]
 stats=fit_stats(xtr[ia]); xt=transform(xtr[ia],stats); xb=transform(xtr[ib],stats); xh=transform(xhold,stats);
 yt=torch.tensor(ytr[ia],dtype=torch.float32,device=dev); yb=torch.tensor(ytr[ib],dtype=torch.float32,device=dev); pt=torch.tensor(np.log(np.maximum(ytr[ia]*0+1e-5,1e-5)),dtype=torch.float32,device=dev)
 # Parent predictions for training rows are supplied by caller through ytr tuple if needed; use parent columns appended externally.
 raise RuntimeError('train_candidate expects parent_train; call train_candidate_with_parent')

def train_candidate_with_parent(spec,xtr,ytr,parent_tr,xhold,parent_hold,seed,out_dir,steps_a=60,steps_b=60,steps_hard=120):
 import torch
 out_dir=Path(out_dir); out_dir.mkdir(parents=True,exist_ok=True); torch.set_num_threads(2); np.random.seed(seed); random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed) if torch.cuda.is_available() else None
 dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); n=len(xtr); split=max(1,n//2); perm=np.random.default_rng(seed).permutation(n); ia,ib=perm[:split],perm[split:]
 stats=fit_stats(xtr[ia]); A= torch.tensor(transform(xtr[ia],stats),dtype=torch.float32,device=dev); B=torch.tensor(transform(xtr[ib],stats),dtype=torch.float32,device=dev); H=torch.tensor(transform(xhold,stats),dtype=torch.float32,device=dev)
 ya=torch.tensor(ytr[ia],dtype=torch.float32,device=dev); yb=torch.tensor(ytr[ib],dtype=torch.float32,device=dev); pa=torch.tensor(np.log(np.maximum(parent_tr[ia],1e-5)),dtype=torch.float32,device=dev); pb=torch.tensor(np.log(np.maximum(parent_tr[ib],1e-5)),dtype=torch.float32,device=dev); ph=torch.tensor(np.log(np.maximum(parent_hold,1e-5)),dtype=torch.float32,device=dev)
 supernet=model_factory(spec,A.shape[1],device=dev); opt=torch.optim.AdamW(supernet.parameters(),lr=.002,weight_decay=.001); supernet.alpha.requires_grad_(False); curve_a=train_phase(supernet,opt,A,pa,ya,steps_a,False); supernet.alpha.requires_grad_(True)
 for p in supernet.parameters(): p.requires_grad=False
 supernet.alpha.requires_grad_(True); opt_a=torch.optim.Adam([supernet.alpha],lr=.01); curve_b=train_phase(supernet,opt_a,B,pb,yb,steps_b,False)
 with torch.no_grad(): mask=make_mask(supernet.alpha.detach().cpu().numpy(),int(spec.get('top_k',TOP_K))); mask_t=torch.tensor(mask,dtype=torch.float32,device=dev)
 # Fresh hard graph: discard supernet W/head and initialize from scratch.
 hard=model_factory(spec,A.shape[1],mask=mask,device=dev); opt_h=torch.optim.AdamW(hard.parameters(),lr=.002,weight_decay=.001); hard.alpha.requires_grad_(False)
 Xall=torch.cat([A,B],0); Yall=torch.cat([ya,yb],0); Pall=torch.cat([pa,pb],0); curve_h=train_phase(hard,opt_h,Xall,Pall,Yall,steps_hard,True)
 with torch.inference_mode(): corr=CORR_SCALE*torch.tanh(hard(H,True)); pred=torch.exp(torch.clamp(ph+corr,-3,8)).cpu().numpy()
 ck={'model':hard.state_dict(),'optimizer':opt_h.state_dict(),'alpha_supernet':supernet.alpha.detach().cpu(),'mask':mask,'stats':stats,'spec':spec,'seed':seed,'curves':{'A':curve_a,'B':curve_b,'hard':curve_h},'rng':_rng_state()}
 torch.save(ck,out_dir/'checkpoint.pt')
 # True restore test, independent module instance and prediction comparison.
 restored=model_factory(spec,A.shape[1],mask=mask,device=dev); rr=torch.load(out_dir/'checkpoint.pt',map_location=dev,weights_only=False); restored.load_state_dict(rr['model']); restored.eval();
 with torch.inference_mode(): pred2=torch.exp(torch.clamp(ph+CORR_SCALE*torch.tanh(restored(H,True)),-3,8)).cpu().numpy()
 diff=float(np.max(np.abs(pred-pred2))); (out_dir/'RESTORE_CHECK.json').write_text(json.dumps({'restore_max_abs':diff,'bitwise':bool(np.array_equal(pred,pred2)),'mask_sha256':hashlib.sha256(mask.tobytes()).hexdigest()},indent=2),encoding='utf-8')
 return {'spec':spec,'seed':seed,'mask':mask.tolist(),'restore_max_abs':diff,'restore_bitwise':bool(np.array_equal(pred,pred2)),'pred':pred,'curves':{'A':curve_a,'B':curve_b,'hard':curve_h},'architecture_split_sizes':[int(len(ia)),int(len(ib))],'mask_density':float(mask.mean())}

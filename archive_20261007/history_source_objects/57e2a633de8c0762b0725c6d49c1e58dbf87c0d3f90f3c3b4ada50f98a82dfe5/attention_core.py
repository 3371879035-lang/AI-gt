"""Feature-token self-attention + two-expert residual model (v21).

Separate family from projection and pairwise-interaction branches.  Feature
salience is learned on a disjoint fit-only split, then hardened and retrained
from fresh weights; iron/time share attention but have separate output heads.
"""
from __future__ import annotations
import hashlib,json,random
from pathlib import Path
import numpy as np

SCALE=.035
def fit_stats(x):
 x=np.asarray(x,np.float64); lo,hi=np.quantile(x,[.005,.995],0); z=np.clip(np.nan_to_num(x),lo,hi); return {'lo':lo.tolist(),'hi':hi.tolist(),'mu':z.mean(0).tolist(),'sd':np.maximum(z.std(0),1e-5).tolist()}
def transform(x,s):
 x=np.asarray(x,np.float64); z=np.clip(np.nan_to_num(x),np.asarray(s['lo']),np.asarray(s['hi'])); return ((z-np.asarray(s['mu']))/np.asarray(s['sd'])).astype(np.float32)
def wmape(pred,y):
 import torch
 return torch.abs(pred-y).sum(0)/torch.clamp(torch.abs(y).sum(0),min=1e-6)
def model_factory(spec,n_inputs,selected=None,device='cpu'):
 import torch
 from torch import nn
 selected=list(range(n_inputs)) if selected is None else list(selected); d=int(spec.get('embed_dim',16)); heads=int(spec.get('heads',2)); width=int(spec.get('head_width',48))
 class Net(nn.Module):
  def __init__(self):
   super().__init__(); self.feature_alpha=nn.Parameter(torch.zeros(n_inputs)); self.embedding=nn.Parameter(torch.randn(n_inputs,d)*.03); self.value=nn.Linear(1,d); self.attn=nn.MultiheadAttention(d,heads,batch_first=True); self.norm=nn.LayerNorm(d); self.gate=nn.Linear(d,2)
   self.experts=nn.ModuleList([nn.Sequential(nn.Linear(d,width),nn.SiLU(),nn.Linear(width,2)) for _ in range(2)])
   for e in self.experts: nn.init.zeros_(e[-1].weight); nn.init.zeros_(e[-1].bias)
  def forward(self,x,hard=False):
   ids=torch.as_tensor(selected,dtype=torch.long,device=x.device); tok=self.value(x[:,ids,None])+self.embedding[ids][None,:,:]; h,_=self.attn(tok,tok,tok,need_weights=False); h=self.norm(h+tok)
   a=self.feature_alpha[ids];
   if hard: a=torch.zeros_like(a)
   w=torch.softmax(a,0); pooled=(h*w[None,:,None]).sum(1); eg=torch.softmax(self.gate(pooled),1); return sum(eg[:,i:i+1]*self.experts[i](pooled) for i in range(2))
 return Net().to(device)
def train_candidate(spec,xtr,ytr,parent_tr,xhold,parent_hold,seed,out_dir,steps_a=80,steps_b=60,steps_hard=140):
 import torch
 out_dir=Path(out_dir);out_dir.mkdir(parents=True,exist_ok=True); torch.set_num_threads(2);np.random.seed(seed);random.seed(seed);torch.manual_seed(seed)
 if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
 dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); n=len(xtr); perm=np.random.default_rng(seed).permutation(n); cut=max(1,n//2);ia,ib=perm[:cut],perm[cut:]; st=fit_stats(xtr[ia]); A=torch.tensor(transform(xtr[ia],st),dtype=torch.float32,device=dev);B=torch.tensor(transform(xtr[ib],st),dtype=torch.float32,device=dev);H=torch.tensor(transform(xhold,st),dtype=torch.float32,device=dev);ya=torch.tensor(ytr[ia],dtype=torch.float32,device=dev);yb=torch.tensor(ytr[ib],dtype=torch.float32,device=dev);pa=torch.tensor(np.log(np.maximum(parent_tr[ia],1e-5)),dtype=torch.float32,device=dev);pb=torch.tensor(np.log(np.maximum(parent_tr[ib],1e-5)),dtype=torch.float32,device=dev);ph=torch.tensor(np.log(np.maximum(parent_hold,1e-5)),dtype=torch.float32,device=dev); k=int(spec.get('feature_top_k',14)); sup=model_factory(spec,A.shape[1],device=dev);sup.feature_alpha.requires_grad_(False);opt=torch.optim.AdamW([p for p in sup.parameters() if p is not sup.feature_alpha],lr=float(spec.get('lr',.002)),weight_decay=.001);ca=[]
 def step(net,opt,x,p,y,steps,hard=False):
  cur=[]
  for _ in range(steps):
   opt.zero_grad(set_to_none=True); pred=torch.exp(torch.clamp(p+SCALE*torch.tanh(net(x,hard)),-3,8)); loss=wmape(pred,y).mean();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),3);opt.step();cur.append(float(loss.detach().cpu()))
  return cur
 ca=step(sup,opt,A,pa,ya,steps_a); [setattr(p,'requires_grad',False) for p in sup.parameters()];sup.feature_alpha.requires_grad_(True);ob=torch.optim.Adam([sup.feature_alpha],lr=float(spec.get('gate_lr',.02)));cb=step(sup,ob,B,pb,yb,steps_b)
 with torch.no_grad(): alpha=sup.feature_alpha.detach().cpu().numpy(); selected=np.argsort(-np.abs(alpha),kind='stable')[:min(k,A.shape[1])].astype(int).tolist()
 hard=model_factory(spec,A.shape[1],selected,dev);hard.feature_alpha.requires_grad_(False);oh=torch.optim.AdamW([p for n,p in hard.named_parameters() if n!='feature_alpha'],lr=float(spec.get('lr',.002)),weight_decay=.001);ch=step(hard,oh,torch.cat([A,B]),torch.cat([pa,pb]),torch.cat([ya,yb]),steps_hard,True)
 hard.eval()
 with torch.inference_mode(): pred=torch.exp(torch.clamp(ph+SCALE*torch.tanh(hard(H,True)),-3,8)).cpu().numpy()
 torch.save({'model':hard.state_dict(),'optimizer':oh.state_dict(),'feature_alpha':sup.feature_alpha.detach().cpu(),'selected_features':selected,'stats':st,'spec':spec,'seed':int(seed),'curves':{'A':ca,'B':cb,'hard':ch},'device':str(dev)},out_dir/'checkpoint.pt');rr=torch.load(out_dir/'checkpoint.pt',map_location=dev,weights_only=False);rest=model_factory(spec,A.shape[1],selected,dev);rest.load_state_dict(rr['model']);rest.eval();
 with torch.inference_mode(): pred2=torch.exp(torch.clamp(ph+SCALE*torch.tanh(rest(H,True)),-3,8)).cpu().numpy()
 diff=float(np.max(np.abs(pred-pred2)));restore={'max_abs':diff,'bitwise':bool(np.array_equal(pred,pred2)),'device':str(dev)};(out_dir/'RESTORE_CHECK.json').write_text(json.dumps(restore,indent=2),encoding='utf-8');return {'pred':pred,'selected_features':selected,'restore':restore,'device':str(dev),'curves':{'A':ca,'B':cb,'hard':ch}}

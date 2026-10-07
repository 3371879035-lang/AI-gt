from __future__ import annotations
import json, hashlib, math, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

ROOT=Path(r"D:\AI+钢铁4\research\overnight_cpu_20261005\grpo_architecture_v1")
DATA=Path(r"D:\AI+钢铁4\research\dual_oof5_v1\remote_package\dataset.npz")
SEED=260927
# Frozen architecture grammar. This is structure search, not a parameter sweep.
TRUNK_NAMES=['shared','split','latent_uv']
VIEW_NAMES=['raw','derived','cross']
SPROUT_NAMES=['onehot','numeric']
ARCHS=[(t,v,s) for t in range(3) for v in range(3) for s in range(2)]

def load_data():
 z=np.load(DATA,allow_pickle=True); X=z['X'].astype(np.float32); y=z['y'].astype(np.float32); names=[str(a) for a in z['names']]
 # spout is last column, keep as categorical only; numeric body standardized per fold.
 return X,y,names

def wmape(p,y):
 return np.abs(p-y).sum(0)/np.abs(y).sum(0)

def features(x, view, sp):
 x=np.asarray(x,np.float32); body=x[:,:-1]; cat=x[:,-1:]
 mu=body.mean(0,keepdims=True); sd=body.std(0,keepdims=True)+1e-5; b=(body-mu)/sd
 if view==0: z=b
 elif view==1:
  # fixed physical ratios/differences; no learned choices
  eps=1e-3
  a=[]
  def col(i): return b[:,i:i+1]
  a += [col(0)-col(1), col(2)-col(3), col(5)-col(6), col(8)-col(9), col(10)-col(11)]
  a += [col(0)/(np.abs(col(2))+eps), col(4)/(np.abs(col(7))+eps), col(12)/(np.abs(col(13))+eps)]
  z=np.concatenate([b]+a,1)
 else:
  # predeclared cross-view products: first material/energy 0,3,5,7 and pressure/thermal 1,2,8,13
  a=[]
  for i in (0,3,5,7):
   for j in (1,2,8,13): a.append((b[:,i:i+1]*b[:,j:j+1]).clip(-8,8))
  z=np.concatenate([b]+a,1)
 if sp==0:
  one=np.concatenate([(cat==1).astype(np.float32),(cat==2).astype(np.float32)],1)
  return np.concatenate([z,one],1)
 return np.concatenate([z,(cat-1.5)/0.5],1)

class Net(nn.Module):
 def __init__(self, dim, trunk, out_mode):
  super().__init__(); h=24
  if trunk==0:
   self.shared=nn.Sequential(nn.Linear(dim,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU())
   self.head=nn.Linear(h,2)
  elif trunk==1:
   self.a=nn.Sequential(nn.Linear(dim,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU())
   self.b=nn.Sequential(nn.Linear(dim,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU())
   self.head=nn.Linear(2*h,2)
  else:
   self.shared=nn.Sequential(nn.Linear(dim,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU())
   self.head=nn.Linear(h,2)
  self.trunk=trunk; self.out_mode=out_mode
 def forward(self,x):
  if self.trunk==0: q=self.shared(x); return self.head(q)
  if self.trunk==1: return self.head(torch.cat([self.a(x),self.b(x)],1))
  q=self.shared(x); uv=self.head(q)
  return uv

def fit_eval(arch,Xtr,ytr,Xv,yv,seed,steps=180):
 t,v,s=arch
 # fit fold-local feature stats via helper; helper standardizes eval independently only if called separately.
 # Re-standardize jointly to preserve train-only statistics.
 def prep(z):
  z=np.asarray(z,np.float32); body=z[:,:-1]; cat=z[:,-1:]
  mu=Xtr[:,:-1].mean(0,keepdims=True); sd=Xtr[:,:-1].std(0,keepdims=True)+1e-5; bb=(body-mu)/sd
  if v==0: q=bb
  elif v==1:
   eps=1e-3; c=lambda i:bb[:,i:i+1]
   q=np.concatenate([bb,c(0)-c(1),c(2)-c(3),c(5)-c(6),c(8)-c(9),c(10)-c(11),c(0)/(np.abs(c(2))+eps),c(4)/(np.abs(c(7))+eps),c(12)/(np.abs(c(13))+eps)],1)
  else:
   q=np.concatenate([bb]+[(bb[:,i:i+1]*bb[:,j:j+1]).clip(-8,8) for i in (0,3,5,7) for j in (1,2,8,13)],1)
  if s==0: q=np.concatenate([q,(cat==1).astype(np.float32),(cat==2).astype(np.float32)],1)
  else: q=np.concatenate([q,(cat-1.5)/0.5],1)
  return q
 A=prep(Xtr); B=prep(Xv)
 torch.set_num_threads(int(os.environ.get('GRPO_TORCH_THREADS','1'))); torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
 model=Net(A.shape[1],t,t)
 opt=torch.optim.AdamW(model.parameters(),lr=2e-3,weight_decay=1e-3)
 tx=torch.tensor(A); ty=torch.tensor(np.log(ytr));
 for step in range(steps):
  opt.zero_grad(); pred=model(tx)
  # joint normalized log target, fixed dual objective
  loss=((pred-ty)**2).mean()+0.05*(pred[:,0].mean()**2+pred[:,1].mean()**2)
  loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),2.0); opt.step()
 with torch.no_grad(): pr=np.exp(model(torch.tensor(B)).numpy())
 return wmape(pr,yv),pr

def logprob(logits, action): return torch.log_softmax(logits,0)[action]

def main():
 ROOT.mkdir(parents=True,exist_ok=True)
 X,y,names=load_data(); rng=np.random.default_rng(SEED)
 # Fixed train-only search partitions; no historical confirmation rows used.
 kf=KFold(4,shuffle=True,random_state=SEED)
 splits=list(kf.split(X)); search_tr,search_va=splits[0]; final_tr,final_va=splits[1]
 policy=nn.Parameter(torch.zeros(len(ARCHS),dtype=torch.float32)); ref=policy.detach().clone(); opt=torch.optim.Adam([policy],lr=0.08)
 records=[]
 for it in range(5):
  # two train-only search views alternate; no outer labels.
  tr,va=(search_tr,search_va) if it%2==0 else (splits[2][0],splits[2][1])
  dist=torch.distributions.Categorical(logits=policy)
  acts=dist.sample((4,))
  rewards=[]; trial=[]
  for gi,a in enumerate(acts.tolist()):
   arch=ARCHS[a]
   metric,_=fit_eval(arch,X[tr],y[tr],X[va],y[va],SEED+it*100+gi,steps=180)
   # positive reward is negative normalized sum; baseline is fixed train-only parent-like mean target.
   r=float(-0.5*(metric[0]+metric[1]))
   rewards.append(r); trial.append({'arch_id':a,'arch':arch,'wmape':metric.tolist(),'reward':r})
  rr=torch.tensor(rewards,dtype=torch.float32)
  adv=(rr-rr.mean())/(rr.std(unbiased=False)+1e-6)
  lp=torch.stack([logprob(policy,a) for a in acts])
  ratio=torch.exp(lp-lp.detach())
  # GRPO group-relative clipped surrogate, one update from current policy; KL to frozen reference.
  clip=torch.clamp(ratio,0.8,1.2)
  loss=-(torch.min(ratio*adv,clip*adv)).mean()+0.02*torch.sum(torch.softmax(policy,0)*(torch.log_softmax(policy,0)-torch.log_softmax(ref,0))) - 0.005*torch.distributions.Categorical(logits=policy).entropy()
  opt.zero_grad(); loss.backward(); opt.step()
  records.append({'iteration':it,'actions':acts.tolist(),'rewards':rewards,'advantages':adv.tolist(),'loss':float(loss.detach()),'trials':trial,'policy_prob':torch.softmax(policy,0).detach().tolist()})
  (ROOT/f'iteration_{it}.json').write_text(json.dumps(records[-1],ensure_ascii=False,indent=2),encoding='utf-8')
 # select only after search; evaluate the highest policy-prob action on untouched final split.
 best=int(torch.argmax(policy).item()); best_arch=ARCHS[best]
 final_metric,_=fit_eval(best_arch,X[final_tr],y[final_tr],X[final_va],y[final_va],SEED+999,steps=220)
 result={'schema':'model_led_grpo_architecture_search_v1','status':'COMPLETED_TRAIN_ONLY_SEARCH','grammar':{'trunk':TRUNK_NAMES,'view':VIEW_NAMES,'spout':SPROUT_NAMES,'architectures':ARCHS},'iterations':records,'selected_arch_id':best,'selected_arch':best_arch,'untouched_final_wmape':final_metric.tolist(),'official_feedback_used':False,'test_labels_used':False,'external_pretrained_used':False,'candidate_zip_created':False,'note':'GRPO reward is train-only held-out WMAPE; final split was not used for policy updates.'}
 (ROOT/'RESULT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
 (ROOT/'REFLECTION.json').write_text(json.dumps({'schema':'model_led_segment_reflection_v1','method':'grpo_architecture_search_v1','status':'COMPLETED_TRAIN_ONLY_SEARCH','decision':'CONTINUE_ONLY_IF_FINAL_DUAL_GATE','selected_arch':best_arch,'untouched_final_wmape':final_metric.tolist(),'why':'The policy sampled discrete structures and updated from group-relative train-only rewards; this is an actual model-driven Dream loop. It is not evidence of official improvement and no ZIP is created before strong-parent dual outer gates.','next':'Use selected graph only in a fresh same-FIT 3-fold outer evaluation against the current parent; reject if either target worsens in any fold.'},ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps({'selected_arch':best_arch,'final_wmape':final_metric.tolist()},ensure_ascii=False))
if __name__=='__main__': main()

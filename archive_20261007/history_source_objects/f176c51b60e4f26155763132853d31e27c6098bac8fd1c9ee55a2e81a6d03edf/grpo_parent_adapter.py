from __future__ import annotations
import os, json, math, random, hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn

ROOT=Path(r"D:\AI+钢铁4\research\overnight_cpu_20261005\grpo_adapter_v1")
DATA=Path(r"D:\AI+钢铁4\research\dual_oof5_v1\remote_package\dataset.npz")
PARENT=Path(r"D:\AI+钢铁4\research\dual_oof5_v1\remote_package\parents_w07")
SEED=260927; C=.35
# Architecture policy grammar: view, trunk, target coupling. Fixed finite structures.
VIEWS=['raw','derived','cross']; TRUNKS=['shared','split']; COUPLINGS=['independent','latent_uv']
ARCHS=[(v,t,c) for v in range(3) for t in range(2) for c in range(2)]

def wmape(p,y): return np.abs(p-y).sum(0)/np.abs(y).sum(0)

def make_feat(x, view, mu, sd):
 x=np.asarray(x,np.float32); b=(x[:,:-1]-mu)/sd; cat=x[:,-1:]
 if view==0: q=b
 elif view==1:
  e=1e-3; c=lambda i:b[:,i:i+1]
  q=np.concatenate([b,c(0)-c(1),c(2)-c(3),c(5)-c(6),c(8)-c(9),c(10)-c(11),c(0)/(np.abs(c(2))+e),c(4)/(np.abs(c(7))+e),c(12)/(np.abs(c(13))+e)],1)
 else:
  q=np.concatenate([b]+[(b[:,i:i+1]*b[:,j:j+1]).clip(-8,8) for i in (0,3,5,7) for j in (1,2,8,13)],1)
 return np.concatenate([q,(cat==1).astype(np.float32),(cat==2).astype(np.float32)],1)

class Adapter(nn.Module):
 def __init__(self,d,trunk,coupling):
  super().__init__(); h=20; self.trunk=trunk; self.coupling=coupling
  if trunk==0:
   self.body=nn.Sequential(nn.Linear(d,h),nn.Tanh(),nn.Linear(h,h),nn.Tanh())
  else:
   self.a=nn.Sequential(nn.Linear(d,h),nn.Tanh(),nn.Linear(h,h),nn.Tanh())
   self.b=nn.Sequential(nn.Linear(d,h),nn.Tanh(),nn.Linear(h,h),nn.Tanh())
  self.head=nn.Linear(h if trunk==0 else 2*h,2)
 def forward(self,x):
  q=self.body(x) if self.trunk==0 else torch.cat([self.a(x),self.b(x)],1)
  z=self.head(q)
  if self.coupling==1:
   # fixed shared contrast transform in parent-relative coordinates
   z=torch.stack([z[:,0]-C*z[:,1], z[:,1]],1)
  return z

def train_action(arch,Xtr,Ytr,Ptr,Xv,Yv,Pv,seed,steps=260):
 view,trunk,coupling=arch; Xtr=np.asarray(Xtr,np.float32); Xv=np.asarray(Xv,np.float32); Ptr=np.asarray(Ptr,np.float32); Pv=np.asarray(Pv,np.float32)
 mu=Xtr[:,:-1].mean(0,keepdims=True); sd=Xtr[:,:-1].std(0,keepdims=True)+1e-5
 A=make_feat(Xtr,view,mu,sd); B=make_feat(Xv,view,mu,sd)
 # parent-relative log coordinates, targets only for train rows
 target=np.column_stack([np.log(Ytr[:,1])-np.log(Ptr[:,1]),(np.log(Ytr[:,0])-C*np.log(Ytr[:,1]))-(np.log(Ptr[:,0])-C*np.log(Ptr[:,1]))]).astype(np.float32)
 torch.set_num_threads(int(os.environ.get('GRPO_TORCH_THREADS','2'))); torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
 m=Adapter(A.shape[1],trunk,coupling); opt=torch.optim.AdamW(m.parameters(),lr=2e-3,weight_decay=2e-3)
 tx=torch.tensor(A); ty=torch.tensor(target)
 for _ in range(steps):
  opt.zero_grad(); z=m(tx); loss=((z-ty)**2).mean()+0.03*(z.mean(0)**2).sum(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(),2.0); opt.step()
 with torch.no_grad(): dz=m(torch.tensor(B)).numpy()
 du=np.clip(dz[:,1],-.025,.025); dv=np.clip(dz[:,0],-.025,.025)
 pred=np.column_stack([Pv[:,0]*np.exp(dv+C*du),Pv[:,1]*np.exp(du)])
 return pred, wmape(pred,Yv)

def worker(args):
 arch_id,Xtr,Ytr,Ptr,Xv,Yv,Pv,seed=args
 pred,metric=train_action(ARCHS[arch_id],Xtr,Ytr,Ptr,Xv,Yv,Pv,seed)
 return {'arch_id':arch_id,'arch':ARCHS[arch_id],'wmape':metric.tolist(),'reward':None}

def load():
 z=np.load(DATA,allow_pickle=True); return z['X'].astype(np.float32),z['y'].astype(np.float32)

def main():
 ROOT.mkdir(parents=True,exist_ok=True); X,y=load()
 # policy reward uses dev0 selection rows only, then freezes; outer capsules are untouched until selection is frozen.
 p0=np.load(PARENT/'dev0'/'predictions.npz',allow_pickle=True); tr=p0['selection_train_idx'].astype(int); va=p0['selection_valid_idx'].astype(int); Ptr=p0['selection_train_oof'].astype(float); Pv=p0['selection_valid_pred'].astype(float)
 Xtr,Xv,Ytr,Yv=X[tr],X[va],y[tr],y[va]; base=wmape(Pv,Yv)
 policy=nn.Parameter(torch.zeros(len(ARCHS),dtype=torch.float32)); ref=policy.detach().clone(); opt=torch.optim.Adam([policy],lr=.12); records=[]
 with ProcessPoolExecutor(max_workers=8) as pool:
  for it in range(6):
   dist=torch.distributions.Categorical(logits=policy); acts=dist.sample((4,)); old_lp=dist.log_prob(acts).detach()
   args=[(int(a),Xtr,Ytr,Ptr,Xv,Yv,Pv,SEED+it*100+i) for i,a in enumerate(acts.tolist())]
   trial=list(pool.map(worker,args))
   for q in trial:
    m=np.asarray(q['wmape']); gain=base-m; q['gain_vs_parent']=gain.tolist(); q['reward']=float(min(gain)+.25*gain.mean())
   rr=torch.tensor([q['reward'] for q in trial],dtype=torch.float32); adv=(rr-rr.mean())/(rr.std(unbiased=False)+1e-6); lp=torch.stack([torch.log_softmax(policy,0)[a] for a in acts]); ratio=torch.exp(lp-old_lp); clipped=torch.clamp(ratio,.8,1.2)
   kl=torch.sum(torch.softmax(policy,0)*(torch.log_softmax(policy,0)-torch.log_softmax(ref,0)))
   loss=-(torch.min(ratio*adv,clipped*adv)).mean()+.03*kl-.005*torch.distributions.Categorical(logits=policy).entropy(); opt.zero_grad(); loss.backward(); opt.step()
   rec={'iteration':it,'actions':acts.tolist(),'old_log_prob':old_lp.tolist(),'rewards':rr.tolist(),'advantages':adv.tolist(),'loss':float(loss.detach()),'kl':float(kl.detach()),'trials':trial,'policy_prob':torch.softmax(policy,0).detach().tolist()}; records.append(rec); (ROOT/f'iteration_{it}.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2),encoding='utf-8')
 best=int(torch.argmax(policy).item()); best_arch=ARCHS[best]
 # Fresh three-fold research outer gate on each capsule. No policy updates or selection labels are read here.
 outs=[]
 for d in range(3):
  p=np.load(PARENT/f'dev{d}'/'predictions.npz',allow_pickle=True); ti=p['train_idx'].astype(int); vi=p['valid_idx'].astype(int); trp=p['train_oof'].astype(float); vp=p['valid_pred'].astype(float)
  pred,met=train_action(best_arch,X[ti],y[ti],trp,X[vi],y[vi],vp,SEED+900+d,steps=320); gp=wmape(vp,y[vi])-met; outs.append({'dev':d,'wmape_parent':wmape(vp,y[vi]).tolist(),'wmape_candidate':met.tolist(),'gain_vs_parent':gp.tolist(),'both_positive':bool(np.all(gp>1e-5))});
  if not outs[-1]['both_positive']: break
 result={'schema':'model_led_grpo_parent_adapter_v1','status':'COMPLETED_PARTIAL' if len(outs)<3 else 'COMPLETED_OUTER_GATE','base_selection_wmape':base.tolist(),'iterations':records,'selected_arch_id':best,'selected_arch':best_arch,'outer':outs,'all_three_dual_positive':bool(len(outs)==3 and all(o['both_positive'] for o in outs)),'official_feedback_used':False,'test_labels_used':False,'external_pretrained_used':False,'candidate_zip_created':False,'reference_note':'W07 capsule is research_reference, not current submitted champion; this is not an official-score claim.'}
 (ROOT/'RESULT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
 refl={'schema':'model_led_segment_reflection_v1','method':'grpo_parent_adapter_v1','status':result['status'],'decision':'FULL_FIT_ONLY_IF_ALL_THREE_DUAL_POSITIVE','selected_arch':best_arch,'selection_base_wmape':base.tolist(),'outer':outs,'why':'A discrete architecture policy was updated from group-relative gains on the train-only selection split. Outer labels were read only after policy freeze. Any failure stops without ZIP.','next':'If all three gates pass, rerun the same adapter from all training rows and independently audit; otherwise keep negative result and generate a new structure.'}
 (ROOT/'REFLECTION.json').write_text(json.dumps(refl,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps({'selected_arch':best_arch,'outer':outs},ensure_ascii=False))
if __name__=='__main__': main()

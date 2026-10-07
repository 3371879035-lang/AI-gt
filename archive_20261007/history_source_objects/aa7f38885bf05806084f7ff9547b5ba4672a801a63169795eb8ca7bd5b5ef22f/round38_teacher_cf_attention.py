"""Round38: teacher-anchored cross-fitted group-cross residual Attention.

A frozen T2 parent is corrected by a tiny group-cross net trained only on
cross-fitted outer-train predictions. Held-out outer labels are never passed to
teacher or student fitting. This is local development evidence only; no ZIP.
"""
from __future__ import annotations
from pathlib import Path
import json, math, hashlib, importlib.util, sys, warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
ROOT=Path(r"D:\AI+钢铁\research\overnight_20260929")
CACHE=ROOT/"pool"; CACHE.mkdir(exist_ok=True)
OUT=ROOT/"round38_teacher_cf_attention.json"; LOG=ROOT/"round38_teacher_cf_attention.log"
SRC=Path(r"D:\AI+钢铁\work\repro\overnight.py")
ns={"__name__":"round38_teacher_cf_attention"}
exec(compile(SRC.read_text(encoding="utf-8").split("T0 = time.time()")[0],str(SRC),"exec"),ns)
D=ns["D"]; BASE=ns["BASE"]; X=np.asarray(ns["X"],float); Y=np.asarray(ns["Y"],float); NAMES=list(ns["NAMES"]); FOLDS=ns["FOLDS"]
BASE_SEEDS=(260927,260928,260931,260932,260933,260934); OUTER=("dev0","dev1","dev2")
STUDENT_SEED=260977; MAX_EPOCHS=180; MIN_EPOCHS=30; PATIENCE=25; EVAL_EVERY=5; CLIP=0.04

def say(s):
 print(s,flush=True)
 with LOG.open("a",encoding="utf-8") as f: f.write(str(s)+"\n")
def sha(a):
 x=np.ascontiguousarray(np.asarray(a)); return hashlib.sha256(str((x.dtype.str,x.shape)).encode()+x.tobytes()).hexdigest()
def parent_valid(f):
 md=np.asarray(ns["MDV2"][f],float)
 vals=[np.asarray(ns["cached_time"]("base",s,f),float) for s in BASE_SEEDS]
 if any(v is None for v in vals): raise RuntimeError("missing frozen parent expert cache "+f)
 return .5*md+.5*np.mean(vals,axis=0)
def fit_teacher(outer_fold,fit_idx,hold_idx,seed_shift):
 """Fold-local MDV2 Anchor + six neural experts, fit only fit_idx."""
 from core import Anchor
 df=ns["frames"].iloc[fit_idx].copy(); dfh=ns["frames"].iloc[hold_idx].copy()
 anchor=Anchor(historical=False).fit(df)
 md=np.asarray(anchor.predict(dfh)[:,1],float)
 vals=[]; epochs={}
 for j,s in enumerate(BASE_SEEDS):
  with threadpool_limits(limits=1):
   pred,meta=D.fit_predict(BASE,X[fit_idx],Y[fit_idx],X[hold_idx],seed=int(s+seed_shift),feature_names=NAMES)
  vals.append(np.asarray(pred[:,1],float)); epochs[str(s)] = int(meta.get("selected_epochs",-1))
 out=.5*md+.5*np.mean(vals,axis=0)
 if not np.isfinite(out).all() or (out<=0).any(): raise FloatingPointError("teacher invalid")
 return out,epochs

def group_ids(names):
 specs=[("pressure",["total_press_diff","upper_press_diff","lower_press_diff"]),("thermal",["furnace_throat_temp","hot_air_temp"]),("burden",["coal_rate","all_quality","coke_rate"]),("operation",["air_press_ratio","spout_no"])]
 out=[]
 for name,fs in specs:
  ids=[names.index(f) for f in fs if f in names]
  if ids: out.append((name,ids))
 return out

class Student:
 def __init__(self,n_features,groups,seed=STUDENT_SEED,width=8):
  import torch
  from torch import nn
  torch.manual_seed(int(seed)); self.torch=torch
  self.width=width; self.groups=groups; self.pairs=[(i,j) for i in range(len(groups)) for j in range(i+1,len(groups))]
  self.channels=n_features+len(self.pairs)
  class Net(nn.Module):
   def __init__(me):
    super().__init__(); w=width; c=self.channels; g=len(groups)
    me.in_w=nn.Parameter(torch.randn(n_features,w)*.12); me.in_b=nn.Parameter(torch.zeros(n_features,w))
    me.q=nn.Parameter(torch.ones(g,w)); me.k=nn.Parameter(torch.ones(g,w)); me.v=nn.Parameter(torch.ones(g,w))
    me.mix=nn.Parameter(torch.randn(c,w,w)/math.sqrt(w)); me.mix_b=nn.Parameter(torch.zeros(c,w))
    me.head=nn.Parameter(torch.zeros(c,w)); me.bias=nn.Parameter(torch.zeros(1))
   def forward(me,z):
    w=width; h=torch.nn.functional.gelu(z[:,:,None]*me.in_w+me.in_b)
    ge=torch.stack([h[:,ids,:].mean(1) for _,ids in groups],dim=1)
    q=ge*me.q[None]; k=ge*me.k[None]; v=ge*me.v[None]
    c=[]
    for i,j in self.pairs:
     score=(q[:,i]*k[:,j]).sum(1)/math.sqrt(w)
     c.append(.5*(v[:,i]+v[:,j])*torch.sigmoid(score)[:,None])
    if c: h=torch.cat([h]+[u[:,None,:] for u in c],dim=1)
    h=torch.nn.functional.gelu(torch.einsum('bfh,fhk->bfk',h,me.mix)+me.mix_b)
    return torch.einsum('bfh,fh->b',h,me.head)/math.sqrt(self.channels)+me.bias
  self.net=Net(); self.net.train(); torch.set_num_threads(1)
 def fit(self,z,t,stop_z,stop_t,epochs,select=True):
  import torch
  tx=torch.tensor(z,dtype=torch.float32); ty=torch.tensor(t,dtype=torch.float32); sx=torch.tensor(stop_z,dtype=torch.float32); sy=torch.tensor(stop_t,dtype=torch.float32)
  opt=torch.optim.AdamW(self.net.parameters(),lr=.001,weight_decay=.01); rng=np.random.default_rng(STUDENT_SEED)
  best_epoch=0; best=float('inf'); no=0; curve=[]
  for ep in range(1,int(epochs)+1):
   self.net.train(); ids=rng.permutation(len(z))
   for a in range(0,len(ids),128):
    ix=ids[a:a+128]; out=self.net(tx[ix]); loss=torch.nn.functional.smooth_l1_loss(out,ty[ix])
    if not torch.isfinite(loss): raise FloatingPointError("student loss nonfinite")
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(self.net.parameters(),3.); opt.step()
   if ep%EVAL_EVERY==0 or ep==epochs:
    self.net.eval()
    with torch.no_grad():
     trp=self.net(tx).numpy(); spp=self.net(sx).numpy()
    trma=float(np.abs(trp-t).mean()); spma=float(np.abs(spp-stop_t).mean())
    curve.append({"epoch":ep,"train_mae":trma,"stop_mae":spma})
    if select:
     if spma < best-1e-9: best=spma; best_epoch=ep; no=0
     else: no += EVAL_EVERY
     if ep>=MIN_EPOCHS and no>=PATIENCE: break
  if not select: best_epoch=int(epochs)
  return best_epoch,curve
 def predict(self,z):
  import torch
  self.net.eval(); out=[]
  with torch.no_grad():
   tx=torch.tensor(z,dtype=torch.float32)
   for a in range(0,len(z),256): out.append(self.net(tx[a:a+256]).numpy())
  return np.concatenate(out)

def student_fit(z,target,seed=STUDENT_SEED):
 rng=np.random.default_rng(seed+17); order=rng.permutation(len(z)); ns=max(1,int(math.ceil(.2*len(z)))); stop=order[:ns]; tr=order[ns:]
 model=Student(z.shape[1],GROUPS,seed=seed,width=8)
 best_epoch,curve=model.fit(z[tr],target[tr],z[stop],target[stop],MAX_EPOCHS,select=True)
 final=Student(z.shape[1],GROUPS,seed=seed,width=8); _,final_curve=final.fit(z,target,z[:1],target[:1],best_epoch,select=False)
 return final,best_epoch,curve,final_curve,tr,stop

def fold_run(f):
 tr,va=FOLDS[f]; tr=np.asarray(tr,int); va=np.asarray(va,int)
 # Three honest OOF teacher chunks. Each hold chunk has teacher fit on the other chunks.
 rng=np.random.default_rng(STUDENT_SEED+hash(f)%1000); perm=rng.permutation(tr); chunks=np.array_split(perm,3)
 oof=np.empty(len(tr),float); chunk_meta=[]
 pos={int(i):j for j,i in enumerate(tr)}
 for ci,hold in enumerate(chunks):
  fit=np.concatenate([c for j,c in enumerate(chunks) if j!=ci])
  pred,ep=fit_teacher(f,fit,hold,seed_shift=ci*100000)
  oof[[pos[int(i)] for i in hold]]=pred
  chunk_meta.append({"chunk":ci,"fit_rows":len(fit),"hold_rows":len(hold),"teacher_epochs":ep,"fit_sha":sha(fit),"hold_sha":sha(hold)})
 ytr=Y[tr,1]; yva=Y[va,1]; pv=parent_valid(f)
 # Student uses standardized sensor features plus log cross-fitted parent value.
 zbase=np.c_[X[tr],np.log(np.clip(oof,1e-6,None))]; zval=np.c_[X[va],np.log(np.clip(pv,1e-6,None))]
 scaler=StandardScaler().fit(zbase); z=scaler.transform(zbase); zv=scaler.transform(zval)
 target=np.log(np.clip(ytr,1e-6,None)/np.clip(oof,1e-6,None))
 student,best_epoch,curve,final_curve,tri,stopi=student_fit(z,target)
 raw=student.predict(zv); corr=np.clip(CLIP*np.tanh(raw),-CLIP,CLIP); cand=pv*np.exp(corr)
 den=float(np.abs(yva).sum()); pw=float(np.abs(yva-pv).sum()/den); cw=float(np.abs(yva-cand).sum()/den)
 # out-of-fold training/outer target diagnostics use same log-ratio coordinate.
 train_raw=student.predict(z); train_mae=float(np.abs(train_raw-target).mean()); outer_target=np.log(np.clip(yva,1e-6,None)/np.clip(pv,1e-6,None)); outer_mae=float(np.abs(raw-outer_target).mean())
 arr_path=CACHE/f"round38_cf_{f}.npz"; np.savez_compressed(arr_path,parent_oof=oof,target=target,parent_valid=pv,candidate_valid=cand,raw_valid=raw,corrected_valid=corr,y_valid=yva)
 row={"fold":f,"score_delta_time_vs_t2":50*(pw-cw),"score_delta_total_vs_t2":50*(pw-cw),"parent_time_wmape":pw,"candidate_time_wmape":cw,"mae_delta_seconds":float(np.abs(yva-cand).mean()-np.abs(yva-pv).mean()),"train_target_mae":train_mae,"outer_target_mae":outer_mae,"train_outer_gap":outer_mae-train_mae,"selected_epoch":best_epoch,"curve":curve,"final_curve":final_curve,"teacher_chunks":chunk_meta,"oof_parent_sha256":sha(oof),"candidate_valid_sha256":sha(cand),"finite":bool(np.isfinite(cand).all()),"positive":bool((cand>0).all()),"count":len(va),"artifact":str(arr_path)}
 say("ROUND38 "+json.dumps({k:v for k,v in row.items() if k not in ('curve','final_curve','teacher_chunks')},ensure_ascii=False)); return row

GROUPS=group_ids(NAMES)

def main():
 LOG.write_text("",encoding="utf-8"); say("ROUND38 start teacher-crossfit group-cross residual Attention; fixed T2 parent; no test labels")
 with ThreadPoolExecutor(max_workers=3) as ex: rows=list(ex.map(fold_run,OUTER))
 ds=[r["score_delta_time_vs_t2"] for r in rows]
 out={"round":38,"proposal":str(ROOT/"ROUND38_PROPOSAL.json"),"parent":"T2_6seed_ProductTime","mechanism":"cross_fitted_teacher_anchored_group_cross_residual_attention","groups":GROUPS,"seeds":[STUDENT_SEED],"rows":rows,"fold_deltas_vs_t2":ds,"mean_delta":float(np.mean(ds)),"worst_fold":float(np.min(ds)),"all_fold_positive":bool(all(d>0 for d in ds)),"valid":bool(all(r["finite"] and r["positive"] for r in rows)),"comparison_boundary":"LOCAL ONLY exact held-out development-fold Time and total deltas vs frozen T2; Iron inherited; no platform score/test labels/RL/upload","no_test_labels_for_fitting":True,"no_rl":True,"no_zip":True,"teacher_oof":"three chunks per outer train; every held chunk teachers fitted on other chunks"}
 OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8"); say("ROUND38 done; no candidate ZIP; summary="+json.dumps({"deltas":ds,"mean":float(np.mean(ds)),"worst":float(np.min(ds))}))
if __name__=="__main__": main()


import sys, json, hashlib, os
import numpy as np, pandas as pd
from pathlib import Path
outer=Path(sys.argv[1]); out=Path(sys.argv[2]); out.mkdir(parents=True,exist_ok=True)
df=pd.read_csv(outer); sp=np.asarray(pd.to_numeric(df['spout']),float); fold=np.asarray(pd.to_numeric(df['fold']),int); truth=np.column_stack([df['true_iron'].astype(float),df['true_time'].astype(float)])
def wmape(y,p): return float(np.abs(y-p).sum()/np.abs(y).sum())
def score(y,p): return 100.0-50.0*(wmape(y[:,0],p[:,0])+wmape(y[:,1],p[:,1]))
def make_x(parent,sp,mu,sd):
 z=(parent-mu)/(sd+1e-12); return np.column_stack([np.ones(len(parent)),z,(sp==1).astype(float),(sp==2).astype(float),(sp==3).astype(float)])
rows=[]
base=np.column_stack([df['parent_iron'].astype(float),df['parent_time'].astype(float)])
for held in sorted(np.unique(fold)):
 tr=fold!=held; te=~tr
 for name in ['parent','selected','integrated']:
  pred=np.column_stack([df[name+'_iron'].astype(float),df[name+'_time'].astype(float)])
  rows.append({'held_fold':int(held),'method':name,'iron_wmape':wmape(truth[te,0],pred[te,0]),'time_wmape':wmape(truth[te,1],pred[te,1]),'score':score(truth[te],pred[te])})
 pred=base.copy()
 for t in range(2):
  for s in [1.,2.,3.]:
   idx=tr&(sp==s); pred[te,t]+=np.mean(truth[idx,t]-base[idx,t]) if idx.any() else 0.0
 rows.append({'held_fold':int(held),'method':'bias_spout','iron_wmape':wmape(truth[te,0],pred[te,0]),'time_wmape':wmape(truth[te,1],pred[te,1]),'score':score(truth[te],pred[te])})
 mu=float(np.mean(base[tr,0])); sd=float(np.std(base[tr,0])); Xtr=make_x(base[tr,0],sp[tr],mu,sd); Xte=make_x(base[te,0],sp[te],mu,sd); pred=base.copy()
 for t in range(2):
  lam=1.0; A=Xtr.T@Xtr+lam*np.eye(Xtr.shape[1]); A[0,0]-=lam; beta=np.linalg.solve(A,Xtr.T@truth[tr,t]); pred[te,t]=Xte@beta
 rows.append({'held_fold':int(held),'method':'affine_spout','iron_wmape':wmape(truth[te,0],pred[te,0]),'time_wmape':wmape(truth[te,1],pred[te,1]),'score':score(truth[te],pred[te])})
res=pd.DataFrame(rows); summary=res.groupby('method',as_index=False)[['iron_wmape','time_wmape','score']].mean()
obj={'schema':'anchored_residual_oof_diagnostic_v2','outer_path':str(outer),'outer_sha256':hashlib.sha256(outer.read_bytes()).hexdigest(),'rows':int(len(df)),'folds':sorted(np.unique(fold).tolist()),'methods':summary.to_dict(orient='records'),'fold_results':res.to_dict(orient='records'),'engineering_repair':'v1 standardized train and held-out folds separately; v2 uses train-fold mu/sd for both','selection_rule':'No query or official labels. Prefer only a method with consistent held-fold gain over parent on both targets; otherwise no deployment candidate.','official_candidate':False}
(out/'OOF_RESULTS_v2.json').write_text(json.dumps(obj,indent=2),encoding='utf-8'); print(json.dumps(obj,indent=2))

"""Round37: new-root mechanistic spline state-transition residual.

A fold-local low-capacity GAM-like representation models Time log-ratio residuals.
The additive spline plus within-pair products encode smooth operating-state transitions,
not a free attention/ratio/mixture model. T2 parent components are refit on each
outer-train split. Iron is inherited byte-identically. No test labels/platform score/RL.
"""
from pathlib import Path
import json, numpy as np, warnings
from threadpoolctl import threadpool_limits
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

ROOT=Path(r"D:\AI+钢铁\research\overnight_20260929")
SRC=Path(r"D:\AI+钢铁\work\repro\overnight.py")
ns={"__name__":"round37_spline_state"}
exec(compile(SRC.read_text(encoding="utf-8").split("T0 = time.time()")[0],str(SRC),"exec"),ns)
Anchor=ns["core"].Anchor
FOLDS=("dev0","dev1","dev2")
BASE_SEEDS=(260927,260928,260931,260932,260933,260934)
NAMES=list(ns["NAMES"])
FEATURES=["air_volume","oxygen","hot_air_temp","furnace_throat_temp","air_press_ratio","upper_press_diff"]
IDX=[NAMES.index(x) for x in FEATURES]
PAIRS=[(0,1),(2,3),(4,5)]
SHRINKS={"spline_additive":0.20,"spline_group_interaction":0.20}
OUT=ROOT/"round37_spline_state.json"; LOG=ROOT/"round37_spline_state.log"

def say(x):
 print(x,flush=True); LOG.open("a",encoding="utf-8").write(str(x)+"\n")

def parent_fold(fold):
 tr,va=ns["FOLDS"][fold]; dftr=ns["frames"].iloc[tr].copy(); dfva=ns["frames"].iloc[va].copy(); Xtr=ns["X"][tr]; Xva=ns["X"][va]; Ytr=ns["Y"][tr];
 anchor=Anchor(historical=False).fit(dftr)
 mdtr=np.asarray(anchor.predict(dftr)[:,1],float); mdva=np.asarray(anchor.predict(dfva)[:,1],float)
 trparts=[]; vaparts=[]; meta={"anchor":"fold_local_core.Anchor"}
 for s in BASE_SEEDS:
  with threadpool_limits(limits=1): pred,m=ns["D"].fit_predict(ns["BASE"],Xtr,Ytr,Xva,seed=s,feature_names=NAMES)
  trparts.append(np.asarray(m["train_predictions"][:,1],float)); vaparts.append(np.asarray(pred[:,1],float)); meta[str(s)]=int(m.get("selected_epochs",-1))
 ptrain=.5*mdtr+.5*np.mean(trparts,axis=0); pvalid=.5*mdva+.5*np.mean(vaparts,axis=0)
 if not np.isfinite(ptrain).all() or not np.isfinite(pvalid).all() or (ptrain<=0).any() or (pvalid<=0).any(): raise ValueError("invalid parent")
 return {"train":ptrain,"valid":pvalid,"ytrain":np.asarray(Ytr[:,1],float),"yvalid":np.asarray(ns["Y"][va,1],float),"meta":meta,"ntrain":len(tr),"nvalid":len(va)}

def feat_build(z, variant, fitted=None):
 # z is imputed/scaled raw selected matrix; additive spline bases are fitted outside.
 pass

def fit_transform(rawtr, rawva, variant):
 imp=SimpleImputer(strategy="median"); scaler=StandardScaler();
 a= scaler.fit_transform(imp.fit_transform(rawtr)); b=scaler.transform(imp.transform(rawva));
 spl=SplineTransformer(n_knots=4,degree=2,knots="quantile",include_bias=False)
 aa=spl.fit_transform(a); bb=spl.transform(b)
 if variant=="spline_additive": return aa,bb,{"n_spline":aa.shape[1],"pair_interactions":0}
 # only within physically linked feature-pair basis products; preserve additive path.
 na=spl.n_knots* spl.degree - 1 if False else None
 # split each feature's spline block; sklearn output has same block size per feature.
 block=aa.shape[1]//len(IDX); cols=[]; colb=[]
 for j in range(len(IDX)):
  cols.append(aa[:,j*block:(j+1)*block]); colb.append(bb[:,j*block:(j+1)*block])
 out=[aa]; outb=[bb]; nint=0
 for i,j in PAIRS:
  out.append((cols[i][:,:,None]*cols[j][:,None,:]).reshape(len(a),-1))
  outb.append((colb[i][:,:,None]*colb[j][:,None,:]).reshape(len(b),-1)); nint += cols[i].shape[1]*cols[j].shape[1]
 return np.concatenate(out,axis=1),np.concatenate(outb,axis=1),{"n_spline":aa.shape[1],"pair_interactions":nint}

rows=[]; parent_meta={}
for fold in FOLDS:
 say("ROUND37 parent start "+fold); parent=parent_fold(fold); parent_meta[fold]={"ntrain":parent["ntrain"],"nvalid":parent["nvalid"],"epochs":parent["meta"]}
 tr,va=ns["FOLDS"][fold]; rawtr=np.asarray(ns["X"][tr][:,IDX],float); rawva=np.asarray(ns["X"][va][:,IDX],float); ptrain=parent["train"]; pvalid=parent["valid"]; ytr=parent["ytrain"]; yva=parent["yvalid"]
 for variant in ("spline_additive","spline_group_interaction"):
  with threadpool_limits(limits=1): ftr,fva,fd=fit_transform(rawtr,rawva,variant)
  target=np.log(np.clip(ytr,1e-6,None)/np.clip(ptrain,1e-6,None)); model=Ridge(alpha=100.0)
  with threadpool_limits(limits=1): model.fit(ftr,target)
  qtr=np.asarray(model.predict(ftr),float); qva=np.asarray(model.predict(fva),float); shrink=SHRINKS[variant]
  cand=pvalid*np.exp(np.clip(shrink*qva,-.08,.08)); ep=np.abs(yva-pvalid); ec=np.abs(yva-cand); den=float(np.abs(yva).sum()); pw=float(ep.sum()/den); cw=float(ec.sum()/den)
  row={"fold":fold,"variant":variant,"score_delta_time_vs_t2":float(50*(pw-cw)),"score_delta_total_vs_t2":float(50*(pw-cw)),"parent_time_wmape":pw,"candidate_time_wmape":cw,"mae_delta_vs_parent":float(ec.mean()-ep.mean()),"train_target_mae":float(np.abs(target-qtr).mean()),"outer_target_mae":float(np.abs(np.log(np.clip(yva,1e-6,None)/np.clip(pvalid,1e-6,None))-qva).mean()),"train_outer_gap":float(np.abs(np.log(np.clip(yva,1e-6,None)/np.clip(pvalid,1e-6,None))-qva).mean()-np.abs(target-qtr).mean()),"features":FEATURES,"feature_shape":fd,"finite":bool(np.isfinite(cand).all()),"positive":bool((cand>0).all()),"count":len(yva),"shrink":shrink}
  rows.append(row); say("ROUND37 "+json.dumps(row,ensure_ascii=False))
summary={}
for variant in ("spline_additive","spline_group_interaction"):
 rr=[r for r in rows if r["variant"]==variant]; ds=[r["score_delta_total_vs_t2"] for r in rr]
 summary[variant]={"fold_deltas_vs_t2":ds,"mean":float(np.mean(ds)),"worst_fold":float(np.min(ds)),"all_fold_positive":bool(all(x>0 for x in ds)),"valid":bool(all(r["finite"] and r["positive"] for r in rr)),"train_outer_gaps":[r["train_outer_gap"] for r in rr]}
res={"round":37,"proposal":str(ROOT/"ROUND37_PROPOSAL.json"),"family":"new_root_segmented_state_interaction","parent":"T2_6seed_ProductTime fold-local refit","parent_formula":"0.5*MDV2 + 0.5*mean(6 T2 Time experts)","rows":rows,"summary":summary,"parent_meta":parent_meta,"comparison_boundary":"LOCAL ONLY exact held-out development-fold Time and total deltas versus T2; Iron inherited exactly; no test labels/platform score/RL/ZIP/upload","no_test_labels_for_fitting":True,"no_rl":True,"no_zip":True,"no_official_score":True,"fixed_recipe_before_scoring":True}
OUT.write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding="utf-8"); say("ROUND37 done; no candidate ZIP created")




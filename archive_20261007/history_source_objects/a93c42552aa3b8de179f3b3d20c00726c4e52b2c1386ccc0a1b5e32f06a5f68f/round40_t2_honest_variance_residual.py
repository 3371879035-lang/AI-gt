"""Round40: honest inner-OOF variance-aware residual ensemble.

All parent predictions used to build residual labels are inner OOF predictions.  The
outer score is held out and compared with a fold-local T2 ProductTime parent.  No
test labels, platform scores, RL, ZIP, or upload are used.
"""
from pathlib import Path
import json, math, hashlib, time, warnings
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT=Path(r"D:\AI+钢铁\research\overnight_20260929")
SRC=Path(r"D:\AI+钢铁\work\repro\overnight.py")
ns={"__name__":"round40_t2_honest_variance_residual"}
exec(compile(SRC.read_text(encoding="utf-8").split("T0 = time.time()")[0], str(SRC), "exec"), ns)
FOLDS=("dev0","dev1","dev2")
SEEDS=(260927,260928,260931,260932,260933,260934)
NAMES=list(ns["NAMES"])
FEATURES=["air_volume","oxygen","hot_air_temp","furnace_throat_temp","air_press_ratio","upper_press_diff"]
IDX=[NAMES.index(x) for x in FEATURES]
OUT=ROOT/"round40_t2_honest_variance_residual.json"
LOG=ROOT/"round40_t2_honest_variance_residual.log"
SHRINK=0.15

def say(x):
    print(x, flush=True)
    with LOG.open("a", encoding="utf-8") as f: f.write(str(x)+"\n")

def metrics(y,p):
    e=np.abs(np.asarray(y)-np.asarray(p)); den=float(np.abs(y).sum())
    return {"mae":float(e.mean()),"wmape":float(e.sum()/den),"finite":bool(np.isfinite(p).all()),"positive":bool((p>0).all()),"count":int(len(p)),"min_prediction":float(np.min(p)),"max_prediction":float(np.max(p))}

def stats_features(raw, expert):
    raw=np.asarray(raw,float); expert=np.asarray(expert,float)
    mean=expert.mean(axis=1); sd=expert.std(axis=1); rg=expert.max(axis=1)-expert.min(axis=1)
    q10=np.quantile(expert,0.10,axis=1); q90=np.quantile(expert,0.90,axis=1)
    mad=np.mean(np.abs(expert-mean[:,None]),axis=1)
    return np.column_stack([raw,mean,sd,rg,q10,q90,mad])

def inner_oof(outer_tr):
    """Create honest parent OOF predictions on the outer train set."""
    pos=np.arange(len(outer_tr),dtype=int); blocks=np.array_split(pos,3)
    oof=np.full((len(outer_tr),len(SEEDS)),np.nan)
    fold_meta=[]
    for k,valpos in enumerate(blocks):
        trpos=np.concatenate([b for j,b in enumerate(blocks) if j!=k])
        tri=outer_tr[trpos]; vai=outer_tr[valpos]
        say(f"ROUND40 inner block {k} train={len(tri)} valid={len(vai)}")
        em=[]
        for seed in SEEDS:
            with threadpool_limits(limits=1):
                pred,meta=ns["D"].fit_predict(ns["BASE"],ns["X"][tri],ns["Y"][tri],ns["X"][vai],seed=seed,feature_names=NAMES)
            oof[valpos,list(SEEDS).index(seed)]=np.asarray(pred[:,1],float)
            em.append({"seed":seed,"selected_epochs":int(meta.get("selected_epochs",-1))})
        fold_meta.append({"block":k,"train_indices_sha256":hashlib.sha256(np.asarray(tri,dtype=np.int64).tobytes()).hexdigest(),"valid_indices_sha256":hashlib.sha256(np.asarray(vai,dtype=np.int64).tobytes()).hexdigest(),"models":em})
    if not np.isfinite(oof).all() or (oof<=0).any(): raise ValueError("invalid inner OOF parent")
    return oof,fold_meta

def outer_parent(fold):
    tr,va=ns["FOLDS"][fold]
    # use the same sealed T2 parent for the outer comparison
    mdtr=ns["mdv2_dev"](fold) if False else None
    mdv=np.asarray(ns["MDV2"][fold],float)
    ex=np.stack([ns["cached_time"]("base",s,fold) for s in SEEDS],axis=1)
    p=.5*mdv+.5*ex.mean(axis=1)
    ytr=np.asarray(ns["Y"][tr,1],float); yva=np.asarray(ns["Y"][va,1],float)
    # inner OOF must be built only from outer-train rows
    oof,meta=inner_oof(tr)
    return tr,va,p,ex,ytr,yva,oof,meta

rows=[]; parent_meta={}
for fold in FOLDS:
    say("ROUND40 outer start "+fold)
    tr,va,pvalid,exvalid,ytr,yva,oof,imeta=outer_parent(fold)
    poof=oof.mean(axis=1)
    rawtr=np.asarray(ns["X"][tr][:,IDX],float); rawva=np.asarray(ns["X"][va][:,IDX],float)
    ftr=stats_features(rawtr,oof); fva=stats_features(rawva,exvalid)
    target=np.log(np.clip(ytr,1e-6,None)/np.clip(poof,1e-6,None))
    prep=Pipeline([("imp",SimpleImputer(strategy="median")),("scale",StandardScaler())])
    ztr=prep.fit_transform(ftr); zva=prep.transform(fva)
    ridge=Ridge(alpha=200.0)
    hgb=HistGradientBoostingRegressor(max_iter=80,learning_rate=.04,max_leaf_nodes=7,l2_regularization=3.0,random_state=260940)
    with threadpool_limits(limits=1):
        ridge.fit(ztr,target); hgb.fit(ztr,target)
    qtr=.5*ridge.predict(ztr)+.5*hgb.predict(ztr); qva=.5*ridge.predict(zva)+.5*hgb.predict(zva)
    corr=np.clip(SHRINK*qva,-.06,.06)
    cand=pvalid*np.exp(corr)
    pm=metrics(yva,pvalid); cm=metrics(yva,cand)
    row={"fold":fold,"parent":pm,"candidate":cm,"score_delta_time_vs_t2":float(50*(pm["wmape"]-cm["wmape"])),"score_delta_total_vs_t2":float(50*(pm["wmape"]-cm["wmape"])),"mae_delta_candidate_minus_parent":float(cm["mae"]-pm["mae"]),"train_target_mae":float(np.abs(target-qtr).mean()),"outer_target_mae":float(np.abs(np.log(np.clip(yva,1e-6,None)/np.clip(pvalid,1e-6,None))-qva).mean()),"train_outer_gap":float(np.abs(np.log(np.clip(yva,1e-6,None)/np.clip(pvalid,1e-6,None))-qva).mean()-np.abs(target-qtr).mean()),"features":FEATURES,"feature_shape":list(ftr.shape),"ridge_alpha":200.0,"hgb":{"max_iter":80,"learning_rate":.04,"max_leaf_nodes":7,"l2_regularization":3.0},"shrink":SHRINK,"clip_log_correction":[-.06,.06],"finite":bool(cm["finite"]),"positive":bool(cm["positive"]),"count":len(yva),"inner_meta":imeta,"inner_oof_parent_sha256":hashlib.sha256(np.asarray(oof,dtype=np.float64).tobytes()).hexdigest()}
    rows.append(row); say("ROUND40 "+json.dumps({k:row[k] for k in ("fold","score_delta_total_vs_t2","mae_delta_candidate_minus_parent","train_target_mae","outer_target_mae","train_outer_gap","finite","positive")},ensure_ascii=False))

ds=[float(r["score_delta_total_vs_t2"]) for r in rows]
res={"round":40,"proposal":str(ROOT/"ROUND40_PROPOSAL.json"),"family":"t2_deep_time_honest_oof_variance_residual_ensemble","parent":"T2_6seed_ProductTime fold-local refit","parent_formula":"0.5*MDV2 + 0.5*mean(six T2 Time experts)","rows":rows,"summary":{"fold_deltas_vs_t2":ds,"mean":float(np.mean(ds)),"worst_fold":float(np.min(ds)),"all_fold_positive":bool(all(x>0 for x in ds)),"valid":bool(all(r["finite"] and r["positive"] for r in rows)),"train_outer_gaps":[r["train_outer_gap"] for r in rows]},"comparison_boundary":"LOCAL ONLY exact held-out development-fold Time and total deltas versus T2; Iron inherited exactly; no test labels/platform score/RL/ZIP/upload","no_test_labels_for_fitting":True,"no_rl":True,"no_zip":True,"no_official_score":True,"fixed_recipe_before_scoring":True}
OUT.write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding="utf-8"); say("ROUND40 done; no candidate ZIP created")

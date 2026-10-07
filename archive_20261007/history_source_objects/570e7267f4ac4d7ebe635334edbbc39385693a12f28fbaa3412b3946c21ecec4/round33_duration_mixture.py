"""Round33 conditional short/mid/long duration mixture.

Fold-local tertile gate plus three regularized experts. T2 parent is refit on
outer train rows; validation rows are used only for the reported exact delta.
Iron, platform feedback, test labels, RL and upload are outside this script.
"""
from pathlib import Path
import json, numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from threadpoolctl import threadpool_limits

ROOT=Path(r"D:\AI+钢铁\research\overnight_20260929")
OUT=ROOT/"round33_duration_mixture.json"; LOG=ROOT/"round33_duration_mixture.log"
SRC=Path(r"D:\AI+钢铁\work\repro\overnight.py"); ns={"__name__":"round33_duration_mixture"}
exec(compile(SRC.read_text(encoding="utf-8").split("T0 = time.time()")[0],str(SRC),"exec"),ns)
FOLDS=("dev0","dev1","dev2"); SEEDS=(260927,260928,260931,260932,260933,260934)

def say(x):
    print(x,flush=True); LOG.open("a",encoding="utf-8").write(str(x)+"\n")
def parent_valid(f):
    md=np.asarray(ns["MDV2"][f],float)
    return .5*md+.5*np.mean([np.asarray(ns["cached_time"]("base",s,f),float) for s in SEEDS],axis=0)
def parent_train(f):
    tr,_=ns["FOLDS"][f]; df=ns["frames"].iloc[tr].copy(); from core import Anchor
    md=np.asarray(Anchor(historical=False).fit(df).predict(df)[:,1],float); vals=[]
    for s in SEEDS:
        with threadpool_limits(limits=1): pred,_=ns["D"].fit_predict(ns["BASE"],ns["X"][tr],ns["Y"][tr],ns["X"][tr],seed=s,feature_names=ns["NAMES"])
        vals.append(np.asarray(pred[:,1],float))
    return .5*md+.5*np.mean(vals,axis=0)
def pipe_gate():
    return Pipeline([("imp",SimpleImputer(strategy="median")),("scale",StandardScaler()),("m",LogisticRegression(C=.35,max_iter=500,random_state=260973))])
def pipe_ridge():
    return Pipeline([("imp",SimpleImputer(strategy="median")),("scale",StandardScaler()),("m",Ridge(alpha=40.0))])
def fit_fold(f):
    tr,va=ns["FOLDS"][f]; Xtr=np.asarray(ns["X"][tr],float); Xva=np.asarray(ns["X"][va],float); ytr=np.asarray(ns["Y"][tr,1],float); yva=np.asarray(ns["Y"][va,1],float)
    cuts=np.quantile(ytr,[1/3,2/3]).astype(float); lab=np.digitize(ytr,cuts,right=False); gate=pipe_gate()
    with threadpool_limits(limits=1): gate.fit(Xtr,lab)
    probs=gate.predict_proba(Xva); pp=np.zeros((len(Xva),3),float)
    for j,c in enumerate(gate.named_steps["m"].classes_): pp[:,int(c)]=probs[:,j]
    pv=parent_valid(f); pt=parent_train(f); direct=np.zeros(len(va)); resid=np.zeros(len(va))
    for c in range(3):
        mask=lab==c
        if mask.sum()<40:
            mu=float(np.median(ytr[mask])) if mask.any() else float(np.median(ytr)); direct+=pp[:,c]*mu; resid+=pp[:,c]*(mu-pt.mean()); continue
        ey=pipe_ridge(); er=pipe_ridge()
        with threadpool_limits(limits=1): ey.fit(Xtr[mask],ytr[mask]); er.fit(Xtr[mask],ytr[mask]-pt[mask])
        direct+=pp[:,c]*ey.predict(Xva); resid+=pp[:,c]*er.predict(Xva)
    cand={"direct_mix_alpha025":pv+.25*(direct-pv),"direct_mix_alpha050":pv+.50*(direct-pv),"residual_mix_alpha025":pv+.25*resid,"residual_mix_alpha050":pv+.50*resid}
    den=float(np.abs(yva).sum()); pw=float(np.abs(yva-pv).sum()/den); rows=[]; ent=float(-np.mean(np.sum(np.clip(pp,1e-12,1)*np.log(np.clip(pp,1e-12,1)),axis=1)))
    for name,z in cand.items():
        cw=float(np.abs(yva-z).sum()/den); rows.append({"fold":f,"candidate":name,"score_delta_time_vs_t2_parent":50*(pw-cw),"parent_time_wmape":pw,"candidate_time_wmape":cw,"mae_delta_vs_parent":float(np.mean(np.abs(yva-z))-np.mean(np.abs(yva-pv))),"finite":bool(np.isfinite(z).all()),"positive":bool((z>0).all()),"count":len(yva),"fold_local_cuts":cuts.tolist(),"gate_class_counts":[int(np.sum(lab==k)) for k in range(3)],"gate_entropy":ent})
    return rows
def main():
    say("ROUND33 start structural=short_mid_long_conditional_mixture comparison=LOCAL_T2_PARENT_ONLY"); rows=[]
    for f in FOLDS:
        rr=fit_fold(f); rows+=rr
        for r in rr: say("ROUND33 "+json.dumps(r,ensure_ascii=False))
    summary={}
    for name in sorted({r["candidate"] for r in rows}):
        rr=[r for r in rows if r["candidate"]==name]; ds=[r["score_delta_time_vs_t2_parent"] for r in rr]
        summary[name]={"fold_deltas_vs_t2_parent":ds,"mean":float(np.mean(ds)),"worst_fold":float(np.min(ds)),"all_fold_positive":bool(all(x>0 for x in ds)),"valid":bool(all(r["finite"] and r["positive"] for r in rr))}
    out={"round":33,"proposal":str(ROOT/"ROUND33_DURATION_MIXTURE_PROPOSAL.json"),"parent":"T2_6seed_ProductTime fold-local refit; Iron inherited","rows":rows,"summary":summary,"comparison_boundary":"LOCAL ONLY exact held-out development-fold Time deltas versus T2; no test labels/platform score","no_test_labels_for_fitting":True,"no_rl":True,"no_zip":True,"no_official_score":True,"fixed_recipe_before_scoring":True}
    OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8"); say("ROUND33 done; no candidate ZIP created")
if __name__=="__main__": main()

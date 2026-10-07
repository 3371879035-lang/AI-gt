"""Round35: fold-local heteroscedastic quantile residual Time experts.

This is a structural distributional correction, not a scalar log/relative
calibration. T2's parent prediction is refit on each outer-train split; q20,
q50 and q80 residual experts are fit using only outer-train rows. Iron is
inherited exactly. No test labels, platform score, RL, ZIP or upload.
"""
from pathlib import Path
import json, math, numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

ROOT=Path(r"D:\AI+钢铁\research\overnight_20260929")
OUT=ROOT/"round35_quantile_residual.json"; LOG=ROOT/"round35_quantile_residual.log"
SRC=Path(r"D:\AI+钢铁\work\repro\overnight.py"); ns={"__name__":"round35_quantile_residual"}
exec(compile(SRC.read_text(encoding="utf-8").split("T0 = time.time()")[0],str(SRC),"exec"),ns)
FOLDS=("dev0","dev1","dev2")
SEEDS=(260927,260928,260931,260932,260933,260934)

def say(x):
    print(x, flush=True)
    with LOG.open("a",encoding="utf-8") as f: f.write(str(x)+"\n")

def parent_valid(f):
    md=np.asarray(ns["MDV2"][f],float)
    return .5*md+.5*np.mean([np.asarray(ns["cached_time"]("base",s,f),float) for s in SEEDS],axis=0)

def parent_train(f):
    tr,_=ns["FOLDS"][f]; df=ns["frames"].iloc[tr].copy(); from core import Anchor
    md=np.asarray(Anchor(historical=False).fit(df).predict(df)[:,1],float)
    vals=[]
    for s in SEEDS:
        with threadpool_limits(limits=1):
            pred,_=ns["D"].fit_predict(ns["BASE"],ns["X"][tr],ns["Y"][tr],ns["X"][tr],seed=s,feature_names=ns["NAMES"])
        vals.append(np.asarray(pred[:,1],float))
    return .5*md+.5*np.mean(vals,axis=0)

def qmodel(q, seed):
    # Low-capacity and regularized to avoid turning quantile spread into an
    # overfit selector. HGB accepts NaN but we sanitize inf for reproducibility.
    return HistGradientBoostingRegressor(
        loss="quantile", quantile=float(q), learning_rate=.035,
        max_iter=140, max_leaf_nodes=15, min_samples_leaf=45,
        l2_regularization=1.0, max_features=.65, early_stopping=False,
        random_state=int(seed))

def fit_fold(f):
    tr,va=ns["FOLDS"][f]
    Xtr=np.asarray(ns["X"][tr],float); Xva=np.asarray(ns["X"][va],float)
    Xtr=np.nan_to_num(Xtr,nan=0.0,posinf=0.0,neginf=0.0); Xva=np.nan_to_num(Xva,nan=0.0,posinf=0.0,neginf=0.0)
    ytr=np.asarray(ns["Y"][tr,1],float); yva=np.asarray(ns["Y"][va,1],float)
    pv=parent_valid(f); pt=parent_train(f); resid=ytr-pt
    models=[]; preds=[]
    for q,seed in ((.20,260935),(.50,260936),(.80,260937)):
        m=qmodel(q,seed)
        with threadpool_limits(limits=1): m.fit(Xtr,resid)
        models.append(m); preds.append(np.asarray(m.predict(Xva),float))
    q20,q50,q80=preds
    spread=np.maximum(q80-q20,1e-3); spread_med=float(np.median(spread))
    conf=np.clip(spread_med/spread,.50,1.50)
    # Fold-local quantile spread and skew are used only as a gate/correction.
    skew=q80+q20-2.0*q50
    cand={
        "q50_alpha025": pv + .25*q50,
        "q50_alpha050": pv + .50*q50,
        "hetero_conf_q50_alpha025": pv + .25*q50*conf,
        "skew_qmix_alpha025": pv + .25*(q50 + .20*skew),
    }
    den=float(np.abs(yva).sum()); pw=float(np.abs(yva-pv).sum()/den); rows=[]
    for name,z in cand.items():
        cw=float(np.abs(yva-z).sum()/den)
        rows.append({
            "fold":f,"candidate":name,
            "score_delta_time_vs_t2_parent":50*(pw-cw),
            "parent_time_wmape":pw,"candidate_time_wmape":cw,
            "mae_delta_vs_parent":float(np.mean(np.abs(yva-z))-np.mean(np.abs(yva-pv))),
            "finite":bool(np.isfinite(z).all()),"positive":bool((z>0).all()),"count":len(yva),
            "q20_q50_q80_std":[float(np.std(q20)),float(np.std(q50)),float(np.std(q80))],
            "spread_median":spread_med,"conf_range":[float(conf.min()),float(conf.max())],
            "resid_train_std":float(np.std(resid)),
        })
    return rows

def main():
    LOG.write_text("",encoding="utf-8")
    say("ROUND35 start structural=heteroscedastic_quantile_residual comparison=LOCAL_T2_PARENT_ONLY")
    rows=[]
    for f in FOLDS:
        rr=fit_fold(f); rows.extend(rr)
        for r in rr: say("ROUND35 "+json.dumps(r,ensure_ascii=False))
    summary={}
    for name in sorted({r["candidate"] for r in rows}):
        rr=[r for r in rows if r["candidate"]==name]; ds=[r["score_delta_time_vs_t2_parent"] for r in rr]
        summary[name]={"fold_deltas_vs_t2_parent":ds,"mean":float(np.mean(ds)),"worst_fold":float(np.min(ds)),"all_fold_positive":bool(all(x>0 for x in ds)),"valid":bool(all(r["finite"] and r["positive"] for r in rr))}
    out={"round":35,"proposal":str(ROOT/"ROUND35_PROPOSAL.json"),"parent":"T2_6seed_ProductTime fold-local refit; Iron inherited","rows":rows,"summary":summary,"comparison_boundary":"LOCAL ONLY exact held-out development-fold Time deltas versus T2; no test labels/platform score","no_test_labels_for_fitting":True,"no_rl":True,"no_zip":True,"no_official_score":True,"fixed_recipe_before_scoring":True}
    OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8"); say("ROUND35 done; no candidate ZIP created")
if __name__=="__main__": main()

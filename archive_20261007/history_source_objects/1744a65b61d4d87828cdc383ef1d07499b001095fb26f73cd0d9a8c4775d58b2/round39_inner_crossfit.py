"""Round39 strict protocol: inner-cross-fit parent residual versus in-sample residual.

Frozen parent T2 = MDV2 + six BASE Time experts. For each outer development fold,
all parent components are refit on outer-train only. The in-sample arm trains a
bounded relative Time correction on that parent's in-sample predictions. The
inner-cross-fit arm first forms OOF parent predictions by three deterministic
inner splits within outer-train, then trains the same correction. This isolates
whether residual-label optimism explains earlier failures.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib, json, os, warnings
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

ROOT=Path(r"D:\AI+钢铁\research\overnight_20260929")
SRC=Path(r"D:\AI+钢铁\work\repro\overnight.py")
ns={"__name__":"round39_inner_crossfit"}
exec(compile(SRC.read_text(encoding="utf-8").split("T0 = time.time()")[0],str(SRC),"exec"),ns)
Anchor=ns["core"].Anchor
FOLDS=("dev0","dev1","dev2")
BASE_SEEDS=(260927,260928,260931,260932,260933,260934)
FEATURES=("air_volume","oxygen","hot_air_temp","furnace_throat_temp","air_press_ratio","upper_press_diff")
NAMES=list(ns["NAMES"]); IDX=[NAMES.index(x) for x in FEATURES]
ALPHA=200.0; SHRINK=.20; CAP=.04; INNER_K=3; MAX_WORKERS=3
OUT=ROOT/"round39_inner_crossfit.json"; LOG=ROOT/"round39_stdout.log"
WARN=warnings.filterwarnings; WARN("ignore")

def say(x):
    line=str(x); print(line,flush=True); LOG.open("a",encoding="utf-8").write(line+"\n")

def sha_arr(x): return hashlib.sha256(np.ascontiguousarray(np.asarray(x)).tobytes()).hexdigest()

def fit_parent(tr_idx, ev_idx):
    """Fold-local T2 parent; returns train/eval predictions and selected epochs."""
    tr_idx=np.asarray(tr_idx,dtype=int); ev_idx=np.asarray(ev_idx,dtype=int)
    dftr=ns["frames"].iloc[tr_idx].copy(); dfev=ns["frames"].iloc[ev_idx].copy(); Xtr=ns["X"][tr_idx]; Xev=ns["X"][ev_idx]; Ytr=ns["Y"][tr_idx]
    anchor=Anchor(historical=False).fit(dftr)
    atr=np.asarray(anchor.predict(dftr)[:,1],float); aev=np.asarray(anchor.predict(dfev)[:,1],float)
    tr_parts=[]; ev_parts=[]; epoch={"anchor":"fold_local_core.Anchor"}
    for seed in BASE_SEEDS:
        with threadpool_limits(limits=1): pred,meta=ns["D"].fit_predict(ns["BASE"],Xtr,Ytr,Xev,seed=seed,feature_names=NAMES)
        tr_parts.append(np.asarray(meta["train_predictions"][:,1],float)); ev_parts.append(np.asarray(pred[:,1],float)); epoch[str(seed)]={"selected_epochs":int(meta.get("selected_epochs",-1)),"minimum_epochs":int(meta.get("minimum_inner_training_epochs",ns["BASE"].get("min_epochs",-1)))}
    ptr=.5*atr+.5*np.mean(tr_parts,axis=0); pev=.5*aev+.5*np.mean(ev_parts,axis=0)
    if not np.isfinite(ptr).all() or not np.isfinite(pev).all() or (ptr<=0).any() or (pev<=0).any(): raise ValueError("invalid T2 parent component")
    return {"train":ptr,"eval":pev,"anchor_train":atr,"anchor_eval":aev,"epochs":epoch}

def correction(raw_tr, raw_ev, parent_tr, parent_ev, y_tr, y_ev, arm):
    imp=SimpleImputer(strategy="median"); scaler=StandardScaler()
    ftr=scaler.fit_transform(imp.fit_transform(raw_tr)); fev=scaler.transform(imp.transform(raw_ev))
    target=(np.asarray(y_tr,float)-parent_tr)/np.clip(parent_tr,1e-6,None)
    model=Ridge(alpha=ALPHA)
    with threadpool_limits(limits=1): model.fit(ftr,target)
    qtr=np.asarray(model.predict(ftr),float); qev=np.asarray(model.predict(fev),float)
    cand=parent_ev*(1+SHRINK*np.clip(qev,-CAP,CAP))
    # target metric is relative to parent; no held-out labels enter fit.
    outer_target=(np.asarray(y_ev,float)-parent_ev)/np.clip(parent_ev,1e-6,None)
    ep=np.abs(np.asarray(y_ev,float)-parent_ev); ec=np.abs(np.asarray(y_ev,float)-cand); den=float(np.abs(y_ev).sum()); pw=float(ep.sum()/den); cw=float(ec.sum()/den)
    return {"arm":arm,"score_delta_time_vs_t2":float(50*(pw-cw)),"score_delta_total_vs_t2":float(50*(pw-cw)),"parent_time_wmape":pw,"candidate_time_wmape":cw,"mae_delta_vs_parent":float(ec.mean()-ep.mean()),"train_target_mae":float(np.abs(target-qtr).mean()),"outer_target_mae":float(np.abs(outer_target-qev).mean()),"train_outer_gap":float(np.abs(outer_target-qev).mean()-np.abs(target-qtr).mean()),"finite":bool(np.isfinite(cand).all()),"positive":bool((cand>0).all()),"count":int(len(y_ev)),"candidate_eval":cand,"q_eval":qev,"q_train":qtr}

def run_fold(fold):
    tr,va=ns["FOLDS"][fold]; tr=np.asarray(tr,int); va=np.asarray(va,int)
    inner_chunks=[np.asarray(c,int) for c in np.array_split(np.arange(len(tr),dtype=int),INNER_K)]
    if any(len(c)==0 for c in inner_chunks): raise ValueError("empty inner split")
    inner_splits=[]; oof=np.full(len(tr),np.nan,float); inner_epochs={}
    # Build OOF parent predictions from inner-train-only fits.
    for j,valid_pos in enumerate(inner_chunks):
        train_pos=np.concatenate([c for k,c in enumerate(inner_chunks) if k!=j])
        info=fit_parent(tr[train_pos],tr[valid_pos]); oof[valid_pos]=info["eval"]; inner_splits.append({"fold":j,"train_positions_sha256":sha_arr(train_pos),"valid_positions_sha256":sha_arr(valid_pos),"train_global_sha256":sha_arr(tr[train_pos]),"valid_global_sha256":sha_arr(tr[valid_pos]),"train_count":int(len(train_pos)),"valid_count":int(len(valid_pos))}); inner_epochs[str(j)]=info["epochs"]
        say(f"ROUND39 {fold} inner{j} complete train={len(train_pos)} valid={len(valid_pos)}")
    if not np.isfinite(oof).all() or (oof<=0).any(): raise ValueError(f"invalid inner OOF parent {fold}")
    # Fit each T2 component once on outer-train; evaluate on train+outer-valid to obtain both arms.
    both=np.concatenate([tr,va]); full=fit_parent(tr,both)
    ptrain=full["train"]; pvalid=full["eval"][len(tr):]; anchor_valid=full["anchor_eval"][len(tr):]
    mdv2_ref=np.asarray(ns["MDV2"][fold],float); mdv2_diff=float(np.max(np.abs(anchor_valid-mdv2_ref)))
    rawtr=np.asarray(ns["X"][tr][:,IDX],float); rawva=np.asarray(ns["X"][va][:,IDX],float); ytr=np.asarray(ns["Y"][tr,1],float); yva=np.asarray(ns["Y"][va,1],float)
    # Same correction model/features/constraints for both arms; only parent residual target differs.
    r_in=correction(rawtr,rawva,ptrain,pvalid,ytr,yva,"insample")
    r_cf=correction(rawtr,rawva,oof,pvalid,ytr,yva,"inner_crossfit")
    # save per-sample training/held-out evidence, including target and parent predictions.
    pred_path=ROOT/f"round39_{fold}_predictions.npz"; np.savez_compressed(pred_path,outer_train_indices=tr,outer_valid_indices=va,target_train=ytr,target_valid=yva,parent_train_insample=ptrain,parent_train_inner_oof=oof,parent_valid=pvalid,candidate_valid_insample=r_in["candidate_eval"],candidate_valid_inner_crossfit=r_cf["candidate_eval"],inner_oof_target=(ytr-oof)/np.clip(oof,1e-6,None),split_hash=np.array([sha_arr(tr),sha_arr(va)],dtype=object))
    r_in.pop("candidate_eval",None); r_in.pop("q_eval",None); r_in.pop("q_train",None); r_cf.pop("candidate_eval",None); r_cf.pop("q_eval",None); r_cf.pop("q_train",None)
    return {"fold":fold,"outer_train_count":int(len(tr)),"outer_valid_count":int(len(va)),"outer_train_sha256":sha_arr(tr),"outer_valid_sha256":sha_arr(va),"inner_splits":inner_splits,"inner_parent_epochs":inner_epochs,"outer_parent_epochs":full["epochs"],"mdv2_anchor_vs_reference_max_abs":mdv2_diff,"mdv2_source_consistent":bool(mdv2_diff<=1e-8),"prediction_npz":str(pred_path),"arms":{"insample":r_in,"inner_crossfit":r_cf}}

def main():
    say(f"ROUND39 start strict inner-crossfit vs in-sample residual parent=T2 seeds={BASE_SEEDS} workers={MAX_WORKERS} alpha={ALPHA} shrink={SHRINK} cap={CAP}")
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        results=list(ex.map(run_fold,FOLDS))
    summary={}
    for arm in ("insample","inner_crossfit"):
        rr=[r["arms"][arm] for r in results]; ds=[x["score_delta_total_vs_t2"] for x in rr]; summary[arm]={"fold_deltas_vs_t2":ds,"mean":float(np.mean(ds)),"worst_fold":float(np.min(ds)),"all_fold_positive":bool(all(x>0 for x in ds)),"valid":bool(all(x["finite"] and x["positive"] for x in rr)),"train_outer_gaps":[x["train_outer_gap"] for x in rr]}
    out={"round":39,"proposal":str(ROOT/"ROUND39_PROPOSAL.json"),"parent":"T2_6seed_ProductTime fold-local refit","parent_formula":"0.5*MDV2 + 0.5*mean(6 frozen T2 Time experts)","features":list(FEATURES),"alpha":ALPHA,"shrink":SHRINK,"cap":CAP,"inner_k":INNER_K,"rows":results,"summary":summary,"curves":"N/A; closed-form Ridge correction, parent neural curves represented by selected epochs in metadata","comparison_boundary":"LOCAL ONLY exact held-out development-fold Time and total deltas versus T2; outer validation labels used only for metrics; no test labels/platform score/RL/ZIP/upload","no_test_labels_for_fitting":True,"no_rl":True,"no_zip":True,"no_official_score":True,"fixed_recipe_before_scoring":True}
    OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2,default=lambda o:o.tolist() if isinstance(o,np.ndarray) else o),encoding="utf-8")
    say("ROUND39 done; no candidate ZIP created")
if __name__=="__main__": main()


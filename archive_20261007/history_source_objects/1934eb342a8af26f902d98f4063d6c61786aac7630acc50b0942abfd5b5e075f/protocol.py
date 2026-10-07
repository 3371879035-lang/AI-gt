"""Contract and OOF scoring helpers for strict_program_dream_v12.

This module deliberately does not train a predictor. It validates the data
contract that a future runner must satisfy before consuming GPU/CPU time.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
try:
    from .search_core import validate_spec
except ImportError:  # direct static audit invocation
    from search_core import validate_spec

SCHEMA = "strict_program_capsule_v12"

def dual_wmape(pred, truth):
    pred, truth = np.asarray(pred, float), np.asarray(truth, float)
    if pred.shape != truth.shape or pred.ndim != 2 or pred.shape[1] != 2: raise ValueError("target shape")
    return np.abs(pred-truth).sum(0) / np.maximum(np.abs(truth).sum(0), 1e-12)

def oof_observation(*, world_id, spec, fold_truth, fold_pred, fold_parent, n_inputs):
    """Build one completed observation from exactly three independent OOF folds.

    fold_truth/pred/parent contain only the development split. The query set is
    intentionally absent. Utility is improvement in the sum of the two WMAPE
    components, so rank updates are aligned to the official two-column loss.
    """
    if len(fold_truth) != 3 or len(fold_pred) != 3 or len(fold_parent) != 3: raise ValueError("three inner folds required")
    gains=[]; fold_scores=[]
    for y,p,base in zip(fold_truth,fold_pred,fold_parent):
        y,p,base=np.asarray(y,float),np.asarray(p,float),np.asarray(base,float)
        if y.shape != p.shape or y.shape != base.shape: raise ValueError("fold shape")
        parent=dual_wmape(base,y); candidate=dual_wmape(p,y); gain=parent-candidate
        gains.append(gain); fold_scores.append({"parent_wmape":parent.tolist(),"candidate_wmape":candidate.tolist(),"gain":gain.tolist()})
    g=np.asarray(gains); mean=g.mean(0)
    # Utility rewards balanced progress, so a time-only win cannot dominate.
    utility=float(np.min(mean)+.25*np.mean(mean))
    validate_spec(spec,n_inputs)
    return {"world_id":str(world_id),"spec":spec,"completed_inner_folds":3,"oof_complete":True,
            "fold_scores":fold_scores,"mean_gain":mean.tolist(),"utility":utility}

def validate_capsule(capsule):
    required={"schema","world_id","x_fit","y_fit","query_x","inner_folds","query_labels"}
    # query_labels must be an explicit null marker, never values.
    if set(capsule) != required: raise ValueError("capsule keys must be exact")
    if capsule["schema"] != SCHEMA: raise ValueError("schema")
    if capsule["query_labels"] is not None: raise ValueError("query labels are forbidden")
    x=np.asarray(capsule["x_fit"]); y=np.asarray(capsule["y_fit"])
    q=np.asarray(capsule["query_x"])
    if x.ndim != 2 or y.shape != (len(x),2) or q.ndim != 2 or q.shape[1] != x.shape[1]: raise ValueError("fit/query shape")
    folds=capsule["inner_folds"]
    if len(folds) != 3: raise ValueError("three inner folds")
    seen=[]
    for f in folds:
        if set(f) != {"train_index","hold_index","y_hold","parent_hold_prediction","parent_fit_source"}: raise ValueError("fold keys")
        if f["parent_fit_source"] != "same_fit_fold_local": raise ValueError("parent provenance")
        seen.extend(f["hold_index"])
        if np.asarray(f["y_hold"]).shape != np.asarray(f["parent_hold_prediction"]).shape: raise ValueError("fold target")
    if sorted(seen) != list(range(len(x))): raise ValueError("OOF holdout coverage")
    return {"schema":SCHEMA,"world_id":str(capsule["world_id"]),"n_fit":len(x),"n_query":len(q),"n_features":x.shape[1],"inner_folds":3,"query_labels":None}

def write_contract(path):
    Path(path).write_text(json.dumps({"schema":SCHEMA,"requires":["official_train_x_y_only","query_x_without_labels","three_complete_OOF_folds","parent_same_fit_fold_local"],"forbids":["outer_truth","query_labels","cross_fold_reward","pretrained_weights","RL_or_GRPO"],"controller":"supervised_pairwise_ranker_plus_DAG_evolution","minimum_group":10,"threads_per_worker":2,"effective_threads":20},indent=2),encoding="utf-8")

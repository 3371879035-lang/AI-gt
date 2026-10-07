from __future__ import annotations

"""Cross-fit stack that keeps the frozen W07 parent and tests two independent
local learners without using outer labels for selection.

This is a single predeclared mechanism, not a hyperparameter sweep: W07,
V20Y and a two-seed soft-tree expert are generated on five inner folds; a
non-negative convex target-wise stack weight is learned from those sealed
inner predictions, then the three-way stack is evaluated once on each outer
fold.  Only the official train labels are used.  The outer labels are read
only after predictions are sealed for reporting.
"""
import hashlib, importlib.util, json, os, random, sys
from pathlib import Path
import numpy as np
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
ROOT.mkdir(parents=True, exist_ok=True)
DATA = Path(r"D:\AI+钢铁4\research\dual_oof5_v1\remote_package")
DATA3 = Path(r"D:\AI+钢铁3\research\cross_project_diagnosis_20261004\cj_om_v1\run_if_gated\remote_package")
OLD = Path(r"D:\AI+钢铁1\repro_repo\_stage\structural_dream_20260927_r20_mechanisms")
V20 = OLD.parent / "v20y_final_20260926"
R17 = OLD.parent / "structural_dream_20260927_r17_roots"

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

oof = load("oof5_source", OLD / "oof5.py")
tree_mod = load("tree_source", R17 / "neural.py")
sys.path.insert(0, str(V20))
from v20y_model import V20Y

def frame(x, names, y=None):
    import pandas as pd
    f = pd.DataFrame(x, columns=names)
    f.insert(0, "sample_id", [f"adapter_row_{i}" for i in range(len(x))])
    if y is not None:
        f["tap_iron"] = y[:, 0]; f["tap_time_len"] = y[:, 1]
    return f

def wmape(pred, truth):
    return (np.abs(np.asarray(pred)-np.asarray(truth)).sum(0) /
            np.abs(np.asarray(truth)).sum(0)).astype(float)

def baseline_fit(x, y, names):
    m = V20Y().fit(frame(x, names, y))
    return np.asarray(m.predict(frame(x, names)), float)

def tree_fit(x, y, xe, seed, names):
    q, m = tree_mod.fit_predict(dict(family="soft_tree", shared=False), x, y, xe,
                                 seed=seed, feature_names=names)
    return np.asarray(q, float), np.asarray(m["train_predictions"], float)

def convex_weights(P, y):
    """Fixed projected coordinate descent on simplex, no tuned parameter."""
    # P: n x 3, y: n.  Scale to relative error so targets remain separate.
    scale = max(float(np.mean(np.abs(y))), 1e-9)
    A = np.asarray(P, float) / scale; b = np.asarray(y, float) / scale
    w = np.full(3, 1.0/3.0)
    for _ in range(200):
        old = w.copy()
        for j in range(3):
            r = b - A @ w + A[:, j]*w[j]
            den = float(np.dot(A[:, j], A[:, j])) + 1e-12
            w[j] = max(0.0, min(1.0, float(np.dot(A[:, j], r)/den)))
        s = float(w.sum()); w = w/s if s > 1e-12 else np.full(3, 1.0/3.0)
        if float(np.max(np.abs(w-old))) < 1e-10: break
    return w

def run_fold(dev):
    z = np.load(DATA3 / "dataset.npz", allow_pickle=True)
    X, y, names = z["X"].astype(float), z["y"].astype(float), [str(a) for a in z["names"]]
    parent = np.load(DATA / "parents_w07" / f"dev{dev}" / "predictions.npz", allow_pickle=True)
    tr, va = parent["train_idx"].astype(int), parent["valid_idx"].astype(int)
    parent_train = np.asarray(parent["train_oof"], float)
    parent_valid = np.asarray(parent["valid_pred"], float)
    xt, yt, xv, yv = X[tr], y[tr], X[va], y[va]
    seed = 260927
    with threadpool_limits(limits=1):
        oof_v = np.empty_like(yt); oof_t = np.empty_like(yt)
        parts=[]
        for k,(itr, iva) in enumerate(KFold(5, shuffle=True, random_state=seed).split(xt)):
            # The baseline is fit once on itr and predicted on the held inner rows.
            m = V20Y().fit(frame(xt[itr], names, yt[itr])); oof_v[iva] = np.asarray(m.predict(frame(xt[iva], names)), float)
            q1,_ = tree_fit(xt[itr], yt[itr], xt[iva], seed, names)
            q2,_ = tree_fit(xt[itr], yt[itr], xt[iva], seed+1, names)
            oof_t[iva] = (q1+q2)/2.0
            parts.append({"fold":k,"train_rows":int(len(itr)),"valid_rows":int(len(iva))})
        P = np.stack([parent_train, oof_v, oof_t], axis=1)
        weights = np.column_stack([convex_weights(P[:,:,j], yt[:,j]) for j in range(2)])
        vm = V20Y().fit(frame(xt, names, yt)); vfull=np.asarray(vm.predict(frame(xv,names)),float)
        q1, t1 = tree_fit(xt, yt, xv, seed, names); q2, t2 = tree_fit(xt, yt, xv, seed+1, names)
        tfull=(q1+q2)/2.0
    pred=np.empty_like(parent_valid)
    for j in range(2): pred[:,j]=weights[0,j]*parent_valid[:,j]+weights[1,j]*vfull[:,j]+weights[2,j]*tfull[:,j]
    out={"dev":int(dev),"seed":seed,"weights":weights.tolist(),"parts":parts,
         "wmape_parent":wmape(parent_valid,yv).tolist(),"wmape_v20y":wmape(vfull,yv).tolist(),
         "wmape_tree":wmape(tfull,yv).tolist(),"wmape_candidate":wmape(pred,yv).tolist(),
         "gain_vs_parent":(wmape(parent_valid,yv)-wmape(pred,yv)).tolist(),
         "inner_oof_parent":wmape(parent_train,yt).tolist(),"inner_oof_v20y":wmape(oof_v,yt).tolist(),
         "inner_oof_tree":wmape(oof_t,yt).tolist(),"official_data_only":True,"outer_labels_after_seal":True}
    np.savez_compressed(ROOT/f"dev{dev}_predictions.npz",valid_idx=va,parent=parent_valid,candidate=pred,truth=yv,weights=weights)
    (ROOT/f"dev{dev}_RESULT.json").write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    return out

def main():
    results=[run_fold(d) for d in (0,1,2)]
    gain=np.asarray([r["gain_vs_parent"] for r in results],float)
    report={"schema":"crossfit_w07_v20y_tree_stack_v1","status":"COMPLETED_LOCAL_OUTER",
            "folds":results,"mean_gain":gain.mean(0).tolist(),
            "all_folds_both_positive":bool(np.all(gain>0)),
            "candidate_zip_created":False,"official_score":None,
            "reflection":"A positive gate would justify a separate full-fit export; otherwise stop this mechanism and do not tune weights."}
    (ROOT/"RESULT.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"all_folds_both_positive":report["all_folds_both_positive"],"mean_gain":report["mean_gain"],"folds":gain.tolist()},ensure_ascii=False))

if __name__ == "__main__": main()

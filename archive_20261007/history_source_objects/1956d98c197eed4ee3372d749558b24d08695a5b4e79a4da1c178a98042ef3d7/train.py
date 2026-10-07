"""Dual-target residual tree with explicit interactions.

Diagnostic-only method family: two ExtraTrees regressors learn log residuals to
the recorded parent, from fit-only standardized raw features and interactions.
The trainer never reads hold labels; score_hold is a post-training diagnostic.
The parent_fit_oof capsule is non-nested, so this is not submission-ready.
"""
from __future__ import annotations
import argparse, hashlib, json, platform, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
CAP_ROOT = Path(r"D:\AI+钢铁4\research\overnight_cpu_20261005\strict_projection_v18\caps")

def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def load(dev: int, fold: int):
    z = np.load(CAP_ROOT / f"dev{dev}.npz", allow_pickle=False)
    tr = z[f"fold_train_{fold}"].astype(np.int64)
    ho = z[f"fold_hold_{fold}"].astype(np.int64)
    if set(tr.tolist()) & set(ho.tolist()): raise ValueError("fold overlap")
    if len(set(tr.tolist())) != len(tr): raise ValueError("duplicate fit indices")
    X, y, p = z["X_fit"].astype(np.float64), z["y_fit"].astype(np.float64), z["parent_fit_oof"].astype(np.float64)
    if not (np.isfinite(X).all() and np.isfinite(y).all() and np.isfinite(p).all()): raise ValueError("nonfinite input")
    return z, tr, ho, X, y, p

def make_features(X: np.ndarray, parent: np.ndarray, center: np.ndarray, scale: np.ndarray,
                  parent_center: np.ndarray, parent_scale: np.ndarray) -> np.ndarray:
    s = (X - center) / scale
    pairs = [(0,3),(0,4),(0,7),(1,2),(1,8),(2,8),(3,4),(3,7),(4,13),
             (5,6),(5,19),(6,7),(7,8),(8,9),(8,10),(9,10),(10,11),
             (12,14),(13,15),(16,17),(18,19),(19,20)]
    inter = np.column_stack([s[:,i] * s[:,j] for i,j in pairs])
    lp = (np.log(np.maximum(parent, 1e-6)) - parent_center) / parent_scale
    return np.concatenate([s, np.clip(s, -8, 8)**2, inter, lp], axis=1)

def fit_fold(dev: int, fold: int, out: Path, seed: int = 251005, trees: int = 300):
    from sklearn.ensemble import ExtraTreesRegressor
    z, tr, ho, X, y, p = load(dev, fold)
    center, scale = X[tr].mean(0), X[tr].std(0)
    scale = np.where(scale > 1e-8, scale, 1.)
    parent_center = np.log(np.maximum(p[tr], 1e-6)).mean(0)
    parent_scale = np.log(np.maximum(p[tr], 1e-6)).std(0)
    parent_scale = np.where(parent_scale > 1e-8, parent_scale, 1.)
    A = make_features(X[tr], p[tr], center, scale, parent_center, parent_scale)
    B = make_features(X[ho], p[ho], center, scale, parent_center, parent_scale)
    delta = np.log(np.maximum(y[tr], 1e-6)) - np.log(np.maximum(p[tr], 1e-6))
    models=[]
    for k in range(2):
        m = ExtraTreesRegressor(n_estimators=int(trees), max_features=0.65,
            min_samples_leaf=8, max_depth=18, n_jobs=2, random_state=int(seed+17*k),
            criterion="squared_error", bootstrap=False)
        m.fit(A, delta[:,k]); models.append(m)
    def pred(F, parent):
        d=np.column_stack([m.predict(F) for m in models])
        return np.exp(np.clip(np.log(np.maximum(parent,1e-6))+np.clip(d,-.18,.18), -3, 8))
    pred_fit, pred_hold = pred(A,p[tr]), pred(B,p[ho])
    out.mkdir(parents=True, exist_ok=True)
    import joblib
    joblib.dump(models, out/"models.joblib", compress=3)
    np.save(out/"fit_prediction.npy", pred_fit); np.save(out/"hold_prediction.npy", pred_hold)
    meta={"schema":"dual_tree_interaction_v1","scientific_label":"single_selection_diagnostic",
      "dev":dev,"fold":fold,"seed":seed,"trees":trees,"feature_count":int(A.shape[1]),
      "fit_count":int(len(tr)),"hold_count":int(len(ho)),"fit_idx":tr.tolist(),"hold_idx":ho.tolist(),
      "fit_labels_used":True,"hold_labels_supplied_to_training":False,"query_labels_loaded":False,
      "parent_source":"strict_projection_v18.parent_fit_oof","nested_oof":False,
      "data_capsule_sha256":sha(CAP_ROOT/f"dev{dev}.npz"),"source_sha256":sha(Path(__file__)),
      "python":sys.version,"platform":platform.platform(),"numpy":np.__version__,
      "random_state":int(seed+1009*dev+fold),"objective":"dual_log_residual_to_parent",
      "parent_feature_stats":"fit_rows_only"}
    (out/"MANIFEST.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    return meta

def wmape(pred, truth):
    return np.abs(pred-truth).sum(0)/np.maximum(np.abs(truth).sum(0),1e-12)

def score_hold(dev:int, fold:int, out:Path):
    z, tr, ho, X, y, p = load(dev,fold)
    pred=np.load(out/"hold_prediction.npy")
    m={"candidate_wmape":wmape(pred,y[ho]).tolist(),"parent_wmape":wmape(p[ho],y[ho]).tolist()}
    m["delta_wmape"]=(np.asarray(m["candidate_wmape"])-np.asarray(m["parent_wmape"])).tolist()
    (out/"HOLD_DIAGNOSTIC_LOCAL_ONLY.json").write_text(json.dumps(m,indent=2),encoding="utf-8")
    return m

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--dev",type=int,default=0); ap.add_argument("--fold",type=int,default=0); ap.add_argument("--out",type=Path,required=True); ap.add_argument("--trees",type=int,default=300); ap.add_argument("--score",action="store_true")
    a=ap.parse_args(); meta=fit_fold(a.dev,a.fold,a.out,trees=a.trees); print(json.dumps(meta,ensure_ascii=False,indent=2))
    if a.score: print(json.dumps(score_hold(a.dev,a.fold,a.out),ensure_ascii=False,indent=2))
if __name__ == "__main__": main()

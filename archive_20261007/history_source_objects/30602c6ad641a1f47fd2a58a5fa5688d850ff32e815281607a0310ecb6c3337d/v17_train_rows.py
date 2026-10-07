"""Same-strength direction test: get V17-lineage predictions on the TRAINING rows by feeding the training
features through the V17 predict path (renamed as test_*), then test overshoot along d = V17iron - V20Yiron."""
import subprocess, sys, shutil, os
from pathlib import Path
import numpy as np
Z = Path("Z:/"); TMP = Z/"research"/"v17_traindir"; TMP.mkdir(parents=True, exist_ok=True)
SRC = Z/"repro_repo"/"work"/"v20y_final_20260926"/"data"
for a, b in (("train_features.csv","test_features.csv"), ("train_samples.csv","test_samples.csv"), ("test_features.csv","test_features_keep.csv")):
    if (SRC/a).exists(): shutil.copy2(SRC/a, TMP/b)
V17 = Path(r"D:\AI+钢铁\work\v17_bagged_latent_20260925\final_repro")
MODEL = Z/"research"/"v17_models"; OUT = Z/"research"/"v17_train_pred.csv"
r = subprocess.run([sys.executable, str(V17/"predict.py"), "--data-dir", str(TMP), "--model-dir", str(MODEL), "--output", str(OUT)],
                   capture_output=True, text=True, cwd=str(V17))
print("rc=%d" % r.returncode, (r.stdout or "")[-300:], (r.stderr or "")[-300:], flush=True)
if OUT.exists():
    v17 = np.genfromtxt(OUT, delimiter=",", dtype=None, encoding="utf-8", names=True)
    iron17 = np.array([float(x) for x in v17["pred_tap_iron"]]); ids17 = [str(x) for x in v17["sample_id"]]
    import pandas as pd, joblib
    sys.path.insert(0, str(Z/"repro_repo"/"work"/"v20y_final_20260926")); import v20y_model  # noqa
    df = pd.read_csv(SRC/"train_features.csv", encoding="utf-8-sig")
    sm = pd.read_csv(SRC/"train_samples.csv", encoding="utf-8-sig")
    df = df.merge(sm[["sample_id","spout_no"]], on="sample_id", how="left")
    pr = np.asarray(joblib.load(Z/"repro_repo"/"work"/"v20y_final_20260926"/"models"/"pipeline.joblib").predict(df))
    y = sm["tap_iron"].to_numpy(float)
    col = 0 if np.mean(np.abs(pr[:,0]-y)) <= np.mean(np.abs(pr[:,1]-y)) else 1
    strong = pr[:, col]
    order = {s: i for i, s in enumerate([str(x) for x in sm["sample_id"]])}
    idx = [order[s] for s in ids17]
    v17a = np.full(len(y), np.nan); v17a[idx] = iron17
    m = np.isfinite(v17a)
    print("matched rows: %d" % m.sum(), flush=True)
    w_s = np.abs(y[m]-strong[m]).sum()/y[m].sum(); w_v = np.abs(y[m]-v17a[m]).sum()/y[m].sum()
    print("all-rows WMAPE: V20Y %.6f | V17 %.6f" % (w_s, w_v), flush=True)
    np.savez_compressed(Z/"research"/"iron_pair_train.npz", v17=v17a, v20y=strong, y=y)
    print("saved: Z:\\research\\iron_pair_train.npz", flush=True)

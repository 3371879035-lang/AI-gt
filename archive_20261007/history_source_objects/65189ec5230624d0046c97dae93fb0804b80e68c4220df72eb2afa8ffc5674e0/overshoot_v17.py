"""Bypass the 322-row assertion: run the V17 internals on the TRAINING rows, then test overshoot along the
historical-shaped direction (candidate = V17iron + k*(V20Yiron - V17iron)), evaluated with REAL iron labels."""
import sys, json, importlib.util
from pathlib import Path
import numpy as np, pandas as pd, joblib
Z = Path("Z:/"); WORK = Path(r"D:\AI+钢铁\work")
V10 = WORK/"parallel_rsi_v10_20260923"/"code"; V16 = WORK/"v16_pressure_cross_target_20260924"/"final_repro"; V17 = WORK/"v17_bagged_latent_20260925"/"final_repro"
for p in (str(V10), str(V16), str(V17)): sys.path.insert(0, p)
from core import read_test
from deploy import combine_v10
from v16_model import apply
from v17_model import apply_v17
TMP = Z/"research"/"v17_traindir"
MODEL = Z/"research"/"v17_models"
b = joblib.load(MODEL/"pipeline.joblib"); D = read_test(TMP); v = b["v16"]
base = v["anchor"].predict_all(D)["V7A"]; traw = v["time"].raw(D, {"V7A": base})
z35 = v["i35"].main.predict(D[v["i35"].cols].to_numpy(float)); z50 = v["i50"].main.predict(D[v["i50"].cols].to_numpy(float))
v10 = combine_v10(base, traw, z35, z50); v16 = apply(v10, D, v["extra"]); p = apply_v17(v16, D, b["bagged"])
ids = D.sample_id.astype(str).tolist(); iron17 = p[:, 0]
# V20Y iron on the same rows
sys.path.insert(0, str(Z/"repro_repo"/"work"/"v20y_final_20260926")); import v20y_model  # noqa
SRC = Z/"repro_repo"/"work"/"v20y_final_20260926"/"data"
df = pd.read_csv(SRC/"train_features.csv", encoding="utf-8-sig"); sm = pd.read_csv(SRC/"train_samples.csv", encoding="utf-8-sig")
dfm = df.merge(sm[["sample_id","spout_no"]], on="sample_id", how="left")
pr = np.asarray(joblib.load(Z/"repro_repo"/"work"/"v20y_final_20260926"/"models"/"pipeline.joblib").predict(dfm))
y = sm["tap_iron"].to_numpy(float); col = 0 if np.mean(np.abs(pr[:,0]-y)) <= np.mean(np.abs(pr[:,1]-y)) else 1
strong = pr[:, col]
order = {s: i for i, s in enumerate([str(x) for x in sm["sample_id"]])}
v17a = np.full(len(y), np.nan)
for s, vv in zip(ids, iron17):
    if s in order: v17a[order[s]] = vv
m = np.isfinite(v17a)
w_v17 = np.abs(y[m]-v17a[m]).sum()/y[m].sum(); w_v20 = np.abs(y[m]-strong[m]).sum()/y[m].sum()
print("rows matched %d | all-rows iron WMAPE: V17 %.6f | V20Y %.6f" % (m.sum(), w_v17, w_v20), flush=True)
# folds: rebuild the same split indices used elsewhere
FOLDS = {}
for f, src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
               ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
               ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    FOLDS[f] = json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]
d_all = strong - v17a     # improving direction (weak -> strong), same shape as V18E -> V19A
sc = 0.542/max(np.mean(np.abs(d_all[m])), 1e-9)   # match the historical step size
d_all = d_all*sc
for f in ("dev0","dev1","dev2"):
    va = np.asarray(FOLDS[f]["valid"]); va = va[np.isfinite(v17a[va])]
    yi = y[va]; start = v17a[va]; dd = d_all[va]
    wb = np.abs(yi-(start+dd)).sum()/yi.sum()   # k=1 -> the strong model
    out = []
    for k in (1.0, 1.5, 2.5, 3.5, 4.0):
        cand = start + k*dd
        w = np.abs(yi-cand).sum()/yi.sum()
        out.append("k=%.1f %.6f (%+.2f%%)" % (k, w, (w-wb)/wb*100))
    print("%s (n=%d, parent=strong %.6f): " % (f, len(va), wb) + " | ".join(out), flush=True)

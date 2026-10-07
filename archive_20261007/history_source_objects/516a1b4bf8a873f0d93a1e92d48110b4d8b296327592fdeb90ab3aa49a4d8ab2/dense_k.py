"""Dense k sweep on folds (same-strength analogue direction) -> pick k* -> build the ticket at k* using the
HISTORICAL direction (V18E->V19A) on the 322 test rows."""
import sys, json, zipfile, hashlib
from pathlib import Path
import numpy as np, pandas as pd, joblib
Z = Path("Z:/"); WORK = Path(r"D:\AI+钢铁\work")
for p in (str(WORK/"parallel_rsi_v10_20260923"/"code"), str(WORK/"v16_pressure_cross_target_20260924"/"final_repro"), str(WORK/"v17_bagged_latent_20260925"/"final_repro")):
    sys.path.insert(0, p)
from core import read_test
from deploy import combine_v10
from v16_model import apply
from v17_model import apply_v17
b = joblib.load(Z/"research"/"v17_models"/"pipeline.joblib"); D = read_test(Z/"research"/"v17_traindir"); v = b["v16"]
base = v["anchor"].predict_all(D)["V7A"]; traw = v["time"].raw(D, {"V7A": base})
z35 = v["i35"].main.predict(D[v["i35"].cols].to_numpy(float)); z50 = v["i50"].main.predict(D[v["i50"].cols].to_numpy(float))
v10 = combine_v10(base, traw, z35, z50); v16 = apply(v10, D, v["extra"]); p = apply_v17(v16, D, b["bagged"])
ids17 = D.sample_id.astype(str).tolist(); iron17 = p[:, 0]
sys.path.insert(0, str(Z/"repro_repo"/"work"/"v20y_final_20260926")); import v20y_model  # noqa
SRC = Z/"repro_repo"/"work"/"v20y_final_20260926"/"data"
df = pd.read_csv(SRC/"train_features.csv", encoding="utf-8-sig"); sm = pd.read_csv(SRC/"train_samples.csv", encoding="utf-8-sig")
pr = np.asarray(joblib.load(Z/"repro_repo"/"work"/"v20y_final_20260926"/"models"/"pipeline.joblib").predict(df.merge(sm[["sample_id","spout_no"]], on="sample_id", how="left")))
y = sm["tap_iron"].to_numpy(float); col = 0 if np.mean(np.abs(pr[:,0]-y)) <= np.mean(np.abs(pr[:,1]-y)) else 1
strong = pr[:, col]
order = {s: i for i, s in enumerate([str(x) for x in sm["sample_id"]])}
v17a = np.full(len(y), np.nan)
for s, vv in zip(ids17, iron17):
    if s in order: v17a[order[s]] = vv
m = np.isfinite(v17a)
d = (strong - v17a)* (0.542/max(np.mean(np.abs(strong[m]-v17a[m])), 1e-9))
FOLDS = {}
for f, src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
               ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
               ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    FOLDS[f] = json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]
ks = [1.0,1.25,1.5,1.75,2.0,2.25,2.5,2.75,3.0,3.25,3.5,3.75,4.0,4.25,4.5,5.0]
curve = {}
for f in ("dev0","dev1","dev2"):
    va = np.asarray(FOLDS[f]["valid"]); va = va[np.isfinite(v17a[va])]
    yi = y[va]; start = v17a[va]; dd = d[va]
    wb = np.abs(yi-(start+dd)).sum()/yi.sum()
    curve[f] = [(k, float((np.abs(yi-(start+k*dd)).sum()/yi.sum()-wb)/wb*100)) for k in ks]
    print("%s: " % f + " ".join("%.2f:%+.3f%%" % c for c in curve[f]), flush=True)
pooled = {k: float(np.mean([dict(curve[f])[k] for f in curve])) for k in ks}
best_k = min(pooled, key=lambda k: pooled[k])
print("POOLED: " + " ".join("%.2f:%+.3f%%" % (k, pooled[k]) for k in ks), flush=True)
print("BEST k* = %.2f (pooled %+.3f%%)" % (best_k, pooled[best_k]), flush=True)
# build ticket at k* on the historical direction
def col_of(p, name):
    d2 = np.genfromtxt(p, delimiter=",", dtype=None, encoding="utf-8", names=True)
    return np.array([float(x) for x in d2[name]])
champ = col_of(r"D:\AI+钢铁\T2_code_submission\model\champion_iron.csv", "pred_tap_iron")
v19a = col_of(r"D:\AI+钢铁\work\v19a_iron_v18e_time_20260926\result.csv", "pred_tap_iron")
v18e = (2.5*v19a - champ)/1.5
iron = v18e + best_k*(v19a - v18e)
t2 = np.genfromtxt(r"D:\AI+钢铁\T2_repro_kit\result.csv", delimiter=",", dtype=None, encoding="utf-8", names=True)
t2_time = np.array([float(x) for x in t2["pred_tap_time_len"]]); ids = [str(x) for x in t2["sample_id"]]
out = Z/"research"/("iron_kstar_%.2f_result.csv" % best_k)
with out.open("w", newline="", encoding="utf-8") as fh:
    fh.write("sample_id,pred_tap_iron,pred_tap_time_len\n")
    for a, bb, cc in zip(ids, iron, t2_time): fh.write("%s,%.10f,%.10f\n" % (a, bb, cc))
zp = Path(r"D:\AI+钢铁1")/("求放过_ironkstar%.2f_bf_tap_predict_round2.zip" % best_k)
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf: zf.write(out, "result.csv")
print("TICKET:", zp.name, "| zip sha", hashlib.sha256(zp.read_bytes()).hexdigest()[:24],
      "| inner", hashlib.sha256(zipfile.ZipFile(zp).read("result.csv")).hexdigest()[:24],
      "| iron shift %+.4f kg" % float((iron-champ).mean()), flush=True)

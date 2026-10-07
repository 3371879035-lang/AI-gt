"""Deployment tickets for the validated mix: pool-aug(w0.74,a0.45,k16) + beta * centered huber shape.
Huber members are retrained on the FULL training set to obtain 322-row predictions (same recipe, mode=huber)."""
import os, sys, json, hashlib, zipfile, importlib.util
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
sys.path.insert(0, r"Z:\driver")
from _common import load_all, t_of, REPO
Z = Path("Z:/"); KIT = Z/"research"/"lineUnion"/"T5_union29_kit"/"model"
def load_mod(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s)
    sys.modules[n] = m; s.loader.exec_module(m); return m
Dext = load_mod('distext', r"Z:\research\dist_ext\distribution_ext.py")
sys.path.insert(0, str(REPO/'work/v20y_final_20260926')); import core
frames = core.read_train(REPO/'work/v20y_final_20260926/data'); NAMES = list(core.ALL_FEATURES)
Xtr = frames[NAMES].to_numpy(float); Ytr = frames[['tap_iron','tap_time_len']].to_numpy(float)
test = core.read_test(REPO/'work/v20y_final_20260926/data'); Xte = test[NAMES].to_numpy(float)
BASE = json.loads((REPO/'work/structural_dream_20260927_r03_submission/CANDIDATES.json').read_text(encoding='utf-8'))[0]['recipe']
HUB = Z/"research"/"huber_full"; HUB.mkdir(parents=True, exist_ok=True)
preds = []
for seed in (263101, 263102, 263103):
    out = HUB/("hub_%d.npz" % seed)
    if not out.exists():
        cfg = dict(BASE); cfg["mode"] = "huber"
        pred, meta = Dext.fit_predict(cfg, Xtr, Ytr, Xte, seed=seed, feature_names=NAMES)
        np.savez_compressed(out, pred=pred)
    with np.load(out) as z: a = z["pred"]
    preds.append(a[:, 1] if a.ndim > 1 and a.shape[1] > 1 else a.ravel())
H = np.mean(preds, axis=0)
print("huber full-train members: %d, mean time %.3f" % (len(preds), float(H.mean())))
# deployment pool-aug arrays
mem = json.loads((KIT/"members.json").read_text(encoding="utf-8"))
X, names, Y, parent_t, cover, folds, n = load_all()
y = Y[:, 1]; SUB = np.where(np.isfinite(parent_t))[0]
sc = []
for m in mem:
    pm = np.full(n, np.nan)
    for f in ("dev0","dev1","dev2"):
        a = t_of(m["tag"], m["seed"], f)
        if a is not None: pm[np.asarray(folds[f]["valid"])] = a
    rr = np.full(n, np.nan)
    for f in ("dev0","dev1","dev2"):
        va = np.asarray(folds[f]["valid"]); rr[va] = np.abs(pm[va]-y[va])
    parts = np.array_split(SUB, 3)
    sc.append((float(np.max([np.nanmean(rr[p]) for p in parts])), m))
sc.sort(key=lambda t: t[0]); ranked = [m for _, m in sc]; base6 = [m for m in mem if m["tag"] == "base"]
def col(ms): return np.stack([np.load(KIT/"experts"/m["npz"])["pred"][:, 1] for m in ms]).mean(0)
with np.load(KIT/"mdv2_time.npz") as z: mdv2 = z["base_time"].copy()
t2 = np.genfromtxt(r"D:\AI+钢铁\T2_repro_kit\result.csv", delimiter=",", dtype=None, encoding="utf-8", names=True)
t2_time = np.array([float(x) for x in t2["pred_tap_time_len"]]); ids = [str(x) for x in t2["sample_id"]]
iron = np.array([float(x) for x in np.genfromtxt(r"D:\AI+钢铁\T2_code_submission\model\champion_iron.csv", delimiter=",", dtype=None, encoding="utf-8", names=True)["pred_tap_iron"]])
P = 0.74*mdv2 + 0.26*col(base6)
A = (1-0.45)*P + 0.45*col(ranked[:16])
C = H - H.mean()   # centered huber shape (mean removed -> no global shift of its own)
for beta, tag in ((0.1, "mix_hub10"), (0.2, "mix_hub20")):
    raw = A + beta*C
    T = raw - (raw.mean() - t2_time.mean())
    out = Z/"research"/("ticket_%s.csv" % tag)
    with out.open("w", newline="", encoding="utf-8") as fh:
        fh.write("sample_id,pred_tap_iron,pred_tap_time_len" + chr(10))
        for sid, ir, tt in zip(ids, iron, T): fh.write("%s,%.10f,%.10f%s" % (sid, ir, tt, chr(10)))
    zp = Path(r"D:\AI+钢铁1")/("求放过_%s_bf_tap_predict_round2.zip" % tag)
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf: zf.write(out, "result.csv")
    print("%-10s beta=%.1f | mean|d| vs T2 %.4f | zip %s | inner %s" % (
        tag, beta, np.mean(np.abs(T-t2_time)), hashlib.sha256(zp.read_bytes()).hexdigest()[:16],
        hashlib.sha256(zipfile.ZipFile(zp).read("result.csv")).hexdigest()[:16]))

"""Build the ticket for the best stage-1 config (larger shape AND lower level than the +0.0014 W07b receipt),
then launch stage-2 fine sweep; a watcher writes results to INBOX for the morning."""
import json, hashlib, zipfile, sys, subprocess, time
from pathlib import Path
import numpy as np
Z = Path("Z:/"); KIT = Z/"research"/"lineUnion"/"T5_union29_kit"/"model"
mem = json.loads((KIT/"members.json").read_text(encoding="utf-8"))
sys.path.insert(0, r"Z:\driver")
from _common import load_all, t_of
X, names, Y, parent_t, cover, folds, n = load_all()
y = Y[:, 1]; SUB = np.where(np.isfinite(parent_t))[0]
# robust selection: worst-of-3-subfolds MAE
sc = []
for m in mem:
    pm = np.full(n, np.nan)
    for f in ("dev0","dev1","dev2"):
        a = t_of(m["tag"], m["seed"], f)
        if a is not None: pm[np.asarray(folds[f]["valid"])] = a
    r = np.full(n, np.nan)
    for f in ("dev0","dev1","dev2"):
        va = np.asarray(folds[f]["valid"]); r[va] = np.abs(pm[va]-y[va])
    parts = np.array_split(SUB, 3)
    sc.append((float(np.max([np.nanmean(r[p]) for p in parts])), m))
sc.sort(key=lambda t: t[0]); ranked = [m for _, m in sc]
base6 = [m for m in mem if m["tag"] == "base"]
def col(ms): return np.stack([np.load(KIT/"experts"/m["npz"])["pred"][:, 1] for m in ms]).mean(0)
with np.load(KIT/"mdv2_time.npz") as z: mdv2 = z["base_time"].copy()
t2 = np.genfromtxt(r"D:\AI+钢铁\T2_repro_kit\result.csv", delimiter=",", dtype=None, encoding="utf-8", names=True)
t2_time = np.array([float(x) for x in t2["pred_tap_time_len"]]); ids = [str(x) for x in t2["sample_id"]]
iron = np.array([float(x) for x in np.genfromtxt(r"D:\AI+钢铁\T2_code_submission\model\champion_iron.csv", delimiter=",", dtype=None, encoding="utf-8", names=True)["pred_tap_iron"]])
for w, a, k, tag in ((0.74, 0.45, 16, "w74a45k16_robust"), (0.74, 0.45, 20, "w74a45k20_mae")):
    P = w*mdv2 + (1-w)*col(base6)
    raw = (1-a)*P + a*col(ranked[:k])
    T = raw - (raw.mean() - t2_time.mean())
    out = Z/"research"/("ticket_%s.csv" % tag)
    with out.open("w", newline="", encoding="utf-8") as fh:
        fh.write("sample_id,pred_tap_iron,pred_tap_time_len\n")
        for sid, ir, tt in zip(ids, iron, T): fh.write("%s,%.10f,%.10f\n" % (sid, ir, tt))
    zp = Path(r"D:\AI+钢铁1")/("求放过_%s_bf_tap_predict_round2.zip" % tag)
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf: zf.write(out, "result.csv")
    print("%-18s raw shift %+.4f | mean|d| vs T2 %.4f | zip %s | inner %s" % (
        tag, raw.mean()-t2_time.mean(), np.mean(np.abs(T-t2_time)),
        hashlib.sha256(zp.read_bytes()).hexdigest()[:16], hashlib.sha256(zipfile.ZipFile(zp).read("result.csv")).hexdigest()[:16]))

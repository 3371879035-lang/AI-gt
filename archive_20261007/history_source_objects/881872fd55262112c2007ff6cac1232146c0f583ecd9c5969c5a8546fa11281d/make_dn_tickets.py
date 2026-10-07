"""Deployment-correct tickets: global level neutralisation on the 322 test rows (the criterion the official
V-law actually penalises), parameterised by (w, alpha, k). Iron column untouched."""
import json, hashlib, zipfile, sys
from pathlib import Path
import numpy as np
Z = Path("Z:/"); KIT = Z/"research"/"lineUnion"/"T5_union29_kit"/"model"
mem = json.loads((KIT/"members.json").read_text(encoding="utf-8"))
sys.path.insert(0, r"Z:\driver")
from _common import load_all, t_of
X, names, Y, parent_t, cover, folds, n = load_all()
y = Y[:, 1]; SUB = np.where(np.isfinite(parent_t))[0]
sc = []
for m in mem:
    pm = np.full(n, np.nan)
    for f in ("dev0","dev1","dev2"):
        a = t_of(m["tag"], m["seed"], f)
        if a is not None: pm[np.asarray(folds[f]["valid"])] = a
    sc.append((float(np.abs(pm[SUB]-y[SUB]).mean()) if np.isfinite(pm[SUB]).all() else 9e9, m))
sc.sort(key=lambda t: t[0]); ranked = [m for _, m in sc]
base6 = [m for m in mem if m["tag"] == "base"]
def col(ms):
    return np.stack([np.load(KIT/"experts"/m["npz"])["pred"][:, 1] for m in ms]).mean(0)
with np.load(KIT/"mdv2_time.npz") as z: mdv2 = z["base_time"].copy()
t2 = np.genfromtxt(r"D:\AI+钢铁\T2_repro_kit\result.csv", delimiter=",", dtype=None, encoding="utf-8", names=True)
t2_time = np.array([float(x) for x in t2["pred_tap_time_len"]]); ids = [str(x) for x in t2["sample_id"]]
champ_iron = np.genfromtxt(r"D:\AI+钢铁\T2_code_submission\model\champion_iron.csv", delimiter=",", dtype=None, encoding="utf-8", names=True)
iron = np.array([float(x) for x in champ_iron["pred_tap_iron"]])
for w, a, k in ((0.80, 0.5, 20), (0.80, 0.5, 23), (0.75, 0.5, 20)):
    P = w*mdv2 + (1-w)*col(base6)
    raw = (1-a)*P + a*col(ranked[:k])
    T = raw - (raw.mean() - t2_time.mean())      # GLOBAL neutralisation (the official criterion)
    out = Z/"research"/("dn_w%.2f_a%.1f_k%d.csv" % (w, a, k))
    with out.open("w", newline="", encoding="utf-8") as fh:
        fh.write("sample_id,pred_tap_iron,pred_tap_time_len\n")
        for sid, ir, tt in zip(ids, iron, T): fh.write("%s,%.10f,%.10f\n" % (sid, ir, tt))
    zp = Path(r"D:\AI+钢铁1")/("求放过_dn_w%02d_a%d_k%d_bf_tap_predict_round2.zip" % (int(w*100), int(a*10), k))
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf: zf.write(out, "result.csv")
    print("%s | time mean %.4f (T2 %.4f) shift %+.4f s | mean|d| vs T2 %.4f | zip %s | inner %s" % (
        zp.name, T.mean(), t2_time.mean(), raw.mean()-t2_time.mean(), np.mean(np.abs(T-t2_time)),
        hashlib.sha256(zp.read_bytes()).hexdigest()[:16], hashlib.sha256(zipfile.ZipFile(zp).read("result.csv")).hexdigest()[:16]))

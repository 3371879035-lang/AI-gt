"""FOURTH LEVEL: final untouched confirmation. Evaluate every engine-promoted world using ONLY seed-6 partitions
(5 folds) that were never used in any selection/ban/promotion decision, plus the level shift. Anti-overfitting check."""
import sys, json, glob
sys.path.insert(0, r"Z:\driver")
from _common import load_all, t_of
import numpy as np
from pathlib import Path
Z = Path("Z:/"); SRC = Z/"research"/"dream_engine"
X, names, Y, parent_t, cover, folds, n = load_all()
y = Y[:, 1]; FL = ("dev0","dev1","dev2")
B6 = [("base", s) for s in (260927,260928,260931,260932,260933,260934)]
P = {f: np.stack([t_of(t, s, f) for t, s in B6]).mean(0) for f in FL}
SUB = np.where(np.isfinite(parent_t))[0]
fc = np.full(n, -1); po = np.full(n, -1)
for ci, f in enumerate(FL):
    fi = np.asarray(folds[f]["valid"]); fc[fi] = ci; po[fi] = np.arange(len(fi))
out = []
for p in sorted(glob.glob(str(SRC/"*.npz"))):
    tag = Path(p).stem
    with np.load(p) as z: W = {f: z[f] for f in FL if f in z.files}
    if len(W) < 3: continue
    order = SUB[np.random.RandomState(6).permutation(len(SUB))]
    ds, lv = [], 0.0
    for i in range(5):
        va = np.isin(SUB, order[i::5])
        pred = np.zeros(len(SUB)); par = np.zeros(len(SUB))
        for ci, f in enumerate(FL):
            m = (fc[SUB] == ci); pred[m] = W[f][po[SUB][m]]; par[m] = P[f][po[SUB][m]]
        lvl = float(np.mean(pred[va]-par[va])); lv = max(lv, abs(lvl))
        ds.append(float((np.abs(y[SUB][va]-(pred[va]-lvl)) - np.abs(y[SUB][va]-par[va])).mean()))
    r = {"world": tag, "seed6_neg": int(sum(1 for d in ds if d < 0)), "seed6_mean": float(np.mean(ds)), "level": lv}
    r["final_ok"] = bool(r["seed6_neg"] >= 4 and r["seed6_mean"] < 0 and lv < 0.01)
    out.append(r)
out.sort(key=lambda r: r["seed6_mean"])
print("%-14s seed6 %d/5  mean %+8.5f s  level %.4f  final_ok=%s" % ("world", 0, 0.0, 0.0, ""))
for r in out:
    print("%-14s seed6 %d/5  mean %+8.5f s  level %.4f  final_ok=%s" % (r["world"], r["seed6_neg"], r["seed6_mean"], r["level"], r["final_ok"]))
print("promoted worlds:", len(out), "| pass final untouched confirmation:", sum(1 for r in out if r["final_ok"]))
with (SRC/"final_confirm.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8") as fh: pass

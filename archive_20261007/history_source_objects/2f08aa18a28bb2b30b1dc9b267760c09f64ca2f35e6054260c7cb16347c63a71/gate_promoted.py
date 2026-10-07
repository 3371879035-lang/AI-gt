"""Gate every engine-promoted world under the standard three-level protocol (sel seeds1-2 / conf 3-4 / TEST 5-6)
plus the level predicate. Each world predicts only its own fold's valid rows, so the union-row protocol applies."""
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
rows = []
for p in sorted(glob.glob(str(SRC/"*.npz"))):
    tag = Path(p).stem
    with np.load(p) as z: W = {f: z[f] for f in FL if f in z.files}
    if len(W) < 3: continue
    b = {1: [], 2: [], 3: []}; lv = 0.0
    for seed in range(1, 7):
        bucket = 1 if seed <= 2 else (2 if seed <= 4 else 3)
        order = SUB[np.random.RandomState(seed).permutation(len(SUB))]
        for i in range(5):
            va_i = order[i::5]; va = np.isin(SUB, va_i)
            pred = np.zeros(len(SUB)); par = np.zeros(len(SUB))
            for ci, f in enumerate(FL):
                m = (fc[SUB] == ci)
                pred[m] = W[f][po[SUB][m]]; par[m] = P[f][po[SUB][m]]
            lvl = float(np.mean(pred[va] - par[va]))
            lv = max(lv, abs(lvl))
            d = np.abs(y[SUB][va] - (pred[va] - lvl)) - np.abs(y[SUB][va] - par[va])
            b[bucket].append(float(d.mean()))
    r = {"world": tag,
         "sel_neg": int(sum(1 for x in b[1] if x < 0)), "sel": float(np.mean(b[1])),
         "conf_neg": int(sum(1 for x in b[2] if x < 0)), "conf": float(np.mean(b[2])),
         "test_neg": int(sum(1 for x in b[3] if x < 0)), "test": float(np.mean(b[3])), "level": lv}
    r["gate"] = bool(r["sel_neg"] >= 8 and r["conf_neg"] >= 8 and r["test_neg"] >= 8 and lv < 0.01)
    r["meets_S4"] = bool(r["gate"] and r["sel"] <= -0.05 and r["conf"] <= -0.05 and r["test"] <= -0.05)
    rows.append(r)
    print("%-12s sel %d/10 (%+.5f) conf %d/10 (%+.5f) TEST %d/10 (%+.5f) level %.4f gate=%s S4=%s" % (
        tag, r["sel_neg"], r["sel"], r["conf_neg"], r["conf"], r["test_neg"], r["test"], r["level"], r["gate"], r["meets_S4"]))
with (SRC/"gate_ledger.jsonl").open("a", encoding="utf-8") as fh:
    for r in rows: fh.write(json.dumps(r)+"\n")
print("evaluated", len(rows), "promoted worlds; gate passes:", sum(1 for r in rows if r["gate"]))

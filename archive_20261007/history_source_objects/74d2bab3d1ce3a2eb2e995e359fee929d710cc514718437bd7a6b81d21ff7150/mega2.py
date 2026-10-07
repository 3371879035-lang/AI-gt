"""mega2: robust blends (simple means of top-k diverse models) + LOFO validation of the greedy blend."""
import sys, json
sys.path.insert(0, r"Z:\driver")
import numpy as np
from pathlib import Path
import newbase_eval as NE
import mega_blend as MB
Z = Path("Z:/"); yb = NE.yb
CMP = MB.CMP
# individual MAE ranking
rank = sorted(CMP.items(), key=lambda kv: np.abs(yb-kv[1]).mean())
print("--- simple mean of top-k by individual MAE ---")
for k in (3, 5, 8, 12, 20, 30, 50):
    names = [n for n, _ in rank[:k]]
    p = np.mean([CMP[n] for n in names], 0)
    print("top%2d mean: MAE %.4f  (%s)" % (k, np.abs(yb-p).mean(), ",".join(names[:8]) + ("..." if k > 8 else "")))
# diverse picks: one per family/recipe
picks = ["m0017","m0037","m0025","m0008","nn17","v_ep500","v_aux35","s260949","s260940","m0013","m0027","m0029"]
print("--- curated blend (12 models) ---")
p = np.mean([CMP[n] for n in picks if n in CMP], 0)
print("curated12 MAE %.4f" % np.abs(yb-p).mean())
p = np.mean([CMP[n] for n in ["m0017","m0037","m0025","m0008","nn17","v_ep500","v_aux35","s260949"]], 0)
print("curated8  MAE %.4f" % np.abs(yb-p).mean())
# LOFO for the greedy selection: choose components on 2 folds, eval on the 3rd
import newbase_eval as NE2
fid = None
n = len(yb)
# fold id per SUB row: rebuild from v20y fold va arrays
foldid = np.full(n, -1); fld = np.load(Z/"research/newpool2/../v20y_retrain/folds/fold_dev0.npz")
import verified_eval as VE
va0 = np.load(Z/"research/v20y_retrain/folds/fold_dev0.npz")["va"]; va1 = np.load(Z/"research/v20y_retrain/folds/fold_dev1.npz")["va"]; va2 = np.load(Z/"research/v20y_retrain/folds/fold_dev2.npz")["va"]
pos = {v: i for i, v in enumerate(VE.SUB)}
for fi, va in enumerate((va0, va1, va2)):
    for v in va:
        if v in pos: foldid[pos[v]] = fi
print("--- greedy LOFO (select on 2 folds, eval on held fold) ---")
for held in (0, 1, 2):
    tr = foldid != held; te = foldid == held
    cur = np.zeros(tr.sum()); chosen = []; best = 1e9
    for step in range(10):
        cand = None
        for name, v in CMP.items():
            mae = np.abs(yb[tr]-(cur*len(chosen)+v[tr])/(len(chosen)+1)).mean()
            if cand is None or mae < cand[0]: cand = (mae, name)
        if cand[0] < best - 1e-4:
            best = cand[0]; chosen.append(cand[1]); cur = np.mean([CMP[n][tr] for n in chosen], 0)
        else: break
    p = np.mean([CMP[n][te] for n in chosen], 0)
    print("held dev%d: chosen %s -> held MAE %.4f" % (held, chosen, np.abs(yb[te]-p).mean()))
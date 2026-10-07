import json, csv
from pathlib import Path
import numpy as np
Z = Path("Z:/"); REPO = Z/"repro_repo"
POOLS = [Z/"research"/"overnight_20260929_new"/"pool", Path("X:/research/overnight_20260929/pool"), Z/"research"/"a4"/"pool", Z/"research"/"a3"/"pool"]
def t_of(tag, seed, fold):
    q = "%s__%s__%s.npz" % (tag, seed, fold)
    for p in POOLS:
        if (p/q).exists():
            with np.load(p/q) as z: return z["time"]
    return None
FOLDS = {}
for f, src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
               ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
               ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    FOLDS[f] = json.loads((REPO/src).read_text(encoding="utf-8"))["fold"]
with (REPO/"work/v20y_final_20260926/data/train_samples.csv").open(encoding="utf-8-sig", newline="") as fh:
    Y = np.array([[float(r["tap_iron"]), float(r["tap_time_len"])] for r in csv.DictReader(fh)])
B6 = [("base", s) for s in (260927,260928,260931,260932,260933,260934)]
u29 = [(m["tag"], m["seed"]) for m in json.loads((Z/"research"/"lineUnion"/"T5_union29_kit"/"model"/"members.json").read_text(encoding="utf-8"))]
a12 = [(m["tag"], m["seed"]) for m in json.loads((Z/"research"/"a4"/"T5_best_r400_kit"/"model"/"members.json").read_text(encoding="utf-8"))]
FL = ("dev0","dev1","dev2")
print("%-6s %10s %10s %11s %11s %10s %10s" % ("fold","mean6","mean29","lvl29-6","lvl12-6","medres6","MAE6"))
tot = {"gain": [], "level": [], "shape": [], "align": []}
for f in FL:
    rows = np.asarray(FOLDS[f]["valid"]); y = Y[rows][:, 1]
    P = np.stack([t_of(t, s, f) for t, s in B6]).mean(0)
    C29 = np.stack([t_of(t, s, f) for t, s in u29]).mean(0)
    C12 = np.stack([t_of(t, s, f) for t, s in a12]).mean(0)
    d29 = float(np.mean(C29) - np.mean(P)); d12 = float(np.mean(C12) - np.mean(P))
    delta_local = float(np.median(y - P))
    mae6, mae29 = float(np.abs(y-P).mean()), float(np.abs(y-C29).mean())
    # decomposition: total gain = MAE(P)-MAE(C29); level = MAE(P)-MAE(P+d29); shape = rest
    lvl = mae6 - float(np.abs(y-(P+d29)).mean()); shp = (mae6 - mae29) - lvl
    # alignment: does the candidate's centered deviation point along -residual?
    cen = C29 - C29.mean() - (P - P.mean()); res = y - P
    al = float(np.corrcoef(cen, res)[0, 1])
    tot["gain"].append(mae6-mae29); tot["level"].append(lvl); tot["shape"].append(shp); tot["align"].append(al)
    print("%-6s %10.3f %10.3f %+11.4f %+11.4f %+10.4f %10.4f" % (f, P.mean(), C29.mean(), d29, d12, delta_local, mae6))
print()
for k in ("gain","level","shape","align"):
    v = np.array(tot[k]); print("pooled %-6s = %+.5f  (per fold %s)" % (k, v.mean(), ", ".join("%+.4f" % x for x in v)))
print()
print("=== per-member level offset vs the six base seeds (fold-averaged, seconds) ===")
offs = []
for (t, s) in u29:
    o = np.mean([float(np.mean(t_of(t, s, f)) - np.mean(np.stack([t_of(a, b, f) for a, b in B6]).mean(0))) for f in FL])
    offs.append((o, t, s))
for o, t, s in sorted(offs):
    print("   %-6s %-7d %+8.4f" % (t, s, o))

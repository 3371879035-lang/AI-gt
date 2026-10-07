import json
from pathlib import Path
import numpy as np, sys
sys.path.insert(0, r"Z:\driver")
from _common import load_all, t_of
Z = Path("Z:/"); KIT = Z/"research"/"lineUnion"/"T5_union29_kit"/"model"
mem = json.loads((KIT/"members.json").read_text(encoding="utf-8"))
X, names, Y, parent_t, cover, folds, n = load_all()
y = Y[:, 1]; SUB = np.where(np.isfinite(parent_t))[0]
rows = []
for m in mem:
    r = np.full(n, np.nan)
    for f in ("dev0","dev1","dev2"):
        a = t_of(m["tag"], m["seed"], f)
        if a is not None: r[np.asarray(folds[f]["valid"])] = np.abs(a - y[np.asarray(folds[f]["valid"])])
    parts = np.array_split(SUB, 3)
    worst = float(np.max([np.nanmean(r[p]) for p in parts]))
    rows.append((worst, m["tag"], m["seed"], float(np.nanmean(r[SUB]))))
rows.sort()
out = ["# pool membership of the frozen tickets (transparency note)",
       "# 29 members; the six official seeds are base/260927,260928,260931,260932,260933,260934",
       "# 'worst3' = worst-of-3-subfolds MAE (the robust selection criterion)"]
for w, tag, seed, mae in rows:
    out.append("%-8s %-8d worst3=%.3f mean=%.3f" % (tag, seed, w, mae))
(Z/"research"/"w74_ticket_pool_members.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out[:8]))
print("... total", len(rows))

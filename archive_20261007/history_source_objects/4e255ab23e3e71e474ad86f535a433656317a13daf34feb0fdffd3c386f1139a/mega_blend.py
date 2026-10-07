"""mega_blend: collect ALL fold predictions (newpool2 seeds, newpool3 variants, newpool4 loop8 variants),
greedy forward blend with replacement on SUB, report the best combination and its MAE."""
import sys, glob, json
sys.path.insert(0, r"Z:\driver")
import numpy as np
from pathlib import Path
import newbase_eval as NE
Z = Path("Z:/")
yb = NE.yb
def collect(root, tagpat="*"):
    out = {}
    for p in sorted((Z/root/"pool").glob("*.npz")):
        name = p.name.split("__")[0]
        if not name.startswith(tagpat.rstrip("*")): continue
        seed = int(p.name.split("__")[1]); fold = p.name.split("__")[2][:-4]
        out.setdefault((name, seed), {})[fold] = str(p)
    rows = {}
    for key, d in out.items():
        if len(d) != 3: continue
        try:
            arrs = {f: np.load(Z/root/"pool"/d[f])["time"] for f in d}
        except Exception: continue
        if any(len(arrs[f]) != len(NE.FO[f]) for f in arrs): continue
        rows[key] = NE.fa(arrs)
    return rows
A = collect("research/newpool2", "d16")
B = collect("research/newpool3", "v_")
C = collect("research/newpool4", "m")
print("pools: newpool2 %d | newpool3 %d | newpool4 %d" % (len(A), len(B), len(C)))
CMP = {}
CMP["nn17"] = NE.NEWM6
for k, v in A.items(): CMP["s%d" % k[1]] = v
for k, v in B.items(): CMP[k[0]] = v
for k, v in C.items(): CMP[k[0]] = v
for name, v in sorted(CMP.items(), key=lambda kv: np.abs(yb-kv[1]).mean())[:15]:
    print("  %-10s MAE %.4f" % (name, np.abs(yb-v).mean()))
pool = list(CMP); cur = np.zeros(len(yb)); chosen = []; best = 1e9
for step in range(20):
    cand = None
    for k in pool:
        mae = np.abs(yb-(cur*len(chosen)+CMP[k])/(len(chosen)+1)).mean()
        if cand is None or mae < cand[0]: cand = (mae, k)
    if cand[0] < best - 1e-4:
        best = cand[0]; chosen.append(cand[1]); cur = np.mean([CMP[k] for k in chosen], 0)
        print("greedy step %2d add %-10s -> MAE %.4f" % (step+1, cand[1], best))
    else: break
print("chosen:", chosen)
json.dump({"chosen": chosen, "mae": best}, open(Z/"research/mega_blend.json", "w"), ensure_ascii=False)
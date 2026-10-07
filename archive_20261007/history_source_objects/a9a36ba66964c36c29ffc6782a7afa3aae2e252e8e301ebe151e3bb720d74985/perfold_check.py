import sys, numpy as np
sys.path.insert(0, r"Z:\driver")
import newbase_eval as NE, verified_eval as VE
from pathlib import Path
Z = Path("Z:/"); yb = NE.yb; FL = ("dev0","dev1","dev2")
SUB = VE.SUB
va = {f: np.load(Z/"research/v20y_retrain/folds"/("fold_%s.npz" % f))["va"] for f in FL}
pos = {v: i for i, v in enumerate(SUB)}
mask = {f: np.array([pos[v] in set() or False for v in SUB]) for f in FL} if False else {}
for f in FL:
    s = set(int(x) for x in va[f]); mask[f] = np.array([int(v) in s for v in SUB])
print("fold sizes", {f: int(mask[f].sum()) for f in FL})
def rowp(root, name, seed):
    d = {}
    for f in FL:
        with np.load(Z/root/"pool"/("%s__%d__%s.npz" % (name, seed, f))) as z: d[f] = z["time"]
    return d
seeds = [260927,260940,260941,260942,260943,260944,260945,260946,260947,260948,260949,260950,260951,260952,260953,260954,260955]
M17p = {f: np.mean([rowp("research/newpool2","d16",s)[f] for s in seeds],0) for f in FL}
print("per-fold blend25 delta vs M17 (neg = better):")
for n, s in [("m0017",280017),("m0037",280037),("m0025",280025),("m0008",280008),("m0013",280013),("m0051",280051)]:
    vp = rowp("research/newpool4", n, s)
    deltas = []
    for f in FL:
        m = mask[f]
        deltas.append(float(np.abs(yb[m]-(0.75*M17p[f]+0.25*vp[f])).mean() - np.abs(yb[m]-M17p[f]).mean()))
    print("  %-6s %s" % (n, " ".join("%+.5f" % x for x in deltas)))
vp = rowp("research/newpool3", "v_ep500", 270005)
deltas = [float(np.abs(yb[mask[f]]-(0.75*M17p[f]+0.25*vp[f])).mean() - np.abs(yb[mask[f]]-M17p[f]).mean()) for f in FL]
print("  %-6s %s" % ("ep500", " ".join("%+.5f" % x for x in deltas)))
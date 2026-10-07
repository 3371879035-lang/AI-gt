"""Honest test of shape-only stacking under the three-level protocol: greedy weights fitted ONLY on each
partition's train rows, scored on its valid rows. Dispersion is zero by construction (per-fold centring)."""
import json, sys, time, glob
sys.path.insert(0, r"Z:\driver")
from _common import load_all, t_of
import numpy as np
from pathlib import Path
Z = Path("Z:/"); KIT = Z/"research"/"lineUnion"/"T5_union29_kit"/"model"; LOGF = Z/"logs"/"shape_stack2.out.txt"
def say(m):
    s = "[%s] %s" % (time.strftime("%H:%M:%S"), m); print(s, flush=True)
    with LOGF.open("a", encoding="utf-8") as fh: fh.write(s + chr(10))
FL = ("dev0","dev1","dev2")
X, names, Y, parent_t, cover, folds, n = load_all()
y = Y[:, 1]; SUB = np.where(np.isfinite(parent_t))[0]
members = {}
mem = json.loads((KIT/"members.json").read_text(encoding="utf-8"))
for m in mem:
    a = {f: t_of(m["tag"], m["seed"], f) for f in FL}
    if all(v is not None for v in a.values()): members["pool/%s/%d" % (m["tag"], m["seed"])] = a
for pat, pre in ((str(Z/"research"/"newpool"/"pool") + "/*.npz", "np"), (str(Z/"research"/"dream_worlds"/"pool") + "/*.npz", "dw")):
    for p in glob.glob(pat):
        nm = Path(p).name.split("__")
        if len(nm) < 3: continue
        fold = nm[2].replace(".npz", "")
        if fold in FL: members.setdefault("%s/%s/%s" % (pre, nm[0], nm[1]), {})[fold] = np.load(p)["time"]
keys = [k for k, v in members.items() if all(f in v for f in FL)]
fo = {f: np.asarray(folds[f]["valid"]) for f in FL}
fc = np.full(n, -1); POS = np.full(n, -1)
for ci, f in enumerate(FL):
    fc[fo[f]] = ci; POS[fo[f]] = np.arange(len(fo[f]))
def full_arr(a):
    o = np.zeros(len(SUB))
    for ci, f in enumerate(FL):
        m = fc[SUB] == ci; o[m] = a[f][POS[SUB[m]]]
    return o
P = full_arr({f: np.stack([t_of(t, s, f) for t, s in (("base",260927),("base",260928),("base",260931),("base",260932),("base",260933),("base",260934))]).mean(0) for f in FL})
Ms = np.stack([full_arr(members[k]) for k in keys])
# per-fold centred shape deviations
D = np.zeros_like(Ms)
for ci, f in enumerate(FL):
    m = fc[SUB] == ci
    for i in range(Ms.shape[0]):
        D[i, m] = (Ms[i, m] - Ms[i, m].mean()) - (P[m] - P[m].mean())
yS = y[SUB]
say("members with all folds: %d ; dispersion is zero by construction" % len(keys))
buckets = {1: [], 2: [], 3: []}
for seed in range(1, 7):
    bucket = 1 if seed <= 2 else (2 if seed <= 4 else 3)
    order = SUB[np.random.RandomState(seed).permutation(len(SUB))]
    for i in range(5):
        va = np.isin(SUB, order[i::5]); tr = ~va
        cur = P.copy(); base = np.abs(yS[tr]-P[tr]).mean(); wsel = []
        for step in range(10):
            gains = []
            for j in range(len(keys)):
                trial = cur[tr] + 0.5*D[j][tr]
                gains.append((np.abs(yS[tr]-trial).mean(), j))
            gains.sort()
            if gains[0][0] >= np.abs(yS[tr]-cur[tr]).mean() - 1e-7: break
            j = gains[0][1]; cur = cur + 0.5*D[j]; wsel.append(keys[j])
        d = float((np.abs(yS[va]-cur[va]) - np.abs(yS[va]-P[va])).mean())
        buckets[bucket].append(d)
for b in (1,2,3):
    arr = np.array(buckets[b]); say("bucket %d: mean %+.5f s  neg %d/%d" % (b, arr.mean(), int((arr<0).sum()), len(arr)))
sel = np.mean(buckets[1]); conf = np.mean(buckets[2]); test = np.mean(buckets[3])
say("POOLED sel %+.5f conf %+.5f test %+.5f | selected-members example: %s" % (sel, conf, test, ", ".join(wsel[:6])))
say("SHAPE-STACK-2 done")

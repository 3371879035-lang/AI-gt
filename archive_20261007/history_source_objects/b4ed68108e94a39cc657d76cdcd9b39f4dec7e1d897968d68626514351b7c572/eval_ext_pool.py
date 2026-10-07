"""eval_ext_pool: re-evaluate the enlarged member pool (kit 29 + Z:/research/newpool/pool) under the
VERIFIED protocol (6 seeds x 5 folds, worst-of-3 robust ranking, train-level neutralisation) and the
3-receipt model gain. Compares old pool vs extended pool on the low-db grid."""
import sys, json, glob, time
sys.path.insert(0, r"Z:\driver")
import numpy as np
import verified_eval as VE
from _common import load_all, t_of
Z = Path = __import__("pathlib").Path("Z:/")
MS, M6, MEM, MDV, PARTS = VE._build()
y = VE.y; SUB = VE.SUB
FL = ("dev0", "dev1", "dev2")
_X, _names, _Y, _parent_t, _cover, _folds, _n = load_all()
FO = {f: np.asarray(_folds[f]["valid"]) for f in FL}
FC = np.full(_n, -1); POS = np.full(_n, -1)
for ci, f in enumerate(FL):
    FC[FO[f]] = ci; POS[FO[f]] = np.arange(len(FO[f]))
def fa(arrs):
    o = np.zeros(len(SUB))
    for ci, f in enumerate(FL):
        m = FC[SUB] == ci; o[m] = arrs[f][POS[SUB][m]]
    return o
# new members
files = glob.glob(str(Z/"research/newpool/pool") + "/*.npz")
NEWKEYS = sorted({(p.split("__")[0].split("/")[-1], int(p.split("__")[1])) for p in files})
def newrow(tag, seed):
    d = {}
    for f in FL:
        p = Z/"research/newpool/pool"/("%s__%d__%s.npz" % (tag, seed, f))
        if not p.exists(): return None
        with np.load(p) as z:
            a = z["time"]
        if len(a) != len(FO[f]): return None
        d[f] = a
    return fa(d)
NEW = {}; bad = 0
for k in NEWKEYS:
    r = newrow(*k)
    if r is None: bad += 1
    else: NEW[k] = r
print("old members %d | new keys %d (bad %d)" % (len(MS), len(NEWKEYS), bad))
ALLKEYS = [("old", i) for i in range(len(MS))] + [("new", k) for k in NEW]
ALLMEM = np.stack([MEM[i] for i in range(len(MS))] + [NEW[k] for k in NEW])
print("extended pool size", ALLMEM.shape[0])
def ev(pool_idx, w, a, k, crit="robust"):
    pool_idx = np.asarray(pool_idx); k = int(min(k, len(pool_idx)))
    P = w*MDV + (1-w)*M6; P05 = 0.5*MDV + 0.5*M6
    b = {1: [], 2: [], 3: []}; db = {1: [], 2: [], 3: []}; disp = 0.0
    for bucket, va, tr in PARTS:
        if crit == "robust":
            parts = np.array_split(np.arange(tr.sum()), 3)
            r = np.abs(ALLMEM[np.ix_(pool_idx, tr)] - y[SUB][tr])
            worst = np.max([r[:, p].mean(1) for p in parts], axis=0)
            pick = pool_idx[np.argsort(worst)[:k]]
        else:
            sc = np.abs(ALLMEM[np.ix_(pool_idx, tr)] - y[SUB][tr]).mean(1)
            pick = pool_idx[np.argsort(sc)[:k]]
        agg = ALLMEM[pick].mean(0)
        pred = (1-a)*P + a*agg
        pred = pred - float(np.mean(pred[tr]-P[tr]))
        disp = max(disp, abs(float(np.mean(pred[va]-P[va]))))
        b[bucket].append(float((np.abs(y[SUB][va]-pred[va]) - np.abs(y[SUB][va]-P[va])).mean()))
        db[bucket].append(float((np.abs(y[SUB][va]-P[va]) - np.abs(y[SUB][va]-P05[va])).mean()))
    o = {"w": w, "a": a, "k": k, "crit": crit, "disp": disp, "sel": float(np.mean(b[1])), "conf": float(np.mean(b[2])),
         "test": float(np.mean(b[3])), "db": float(np.mean(db[1]))}
    o["neg"] = "%d/%d/%d" % (sum(1 for x in b[1] if x < 0), sum(1 for x in b[2] if x < 0), sum(1 for x in b[3] if x < 0))
    o["g3"] = -50.0*(0.314*o["sel"]+0.484*o["db"])/126.3738
    return o
if __name__ == "__main__":
    old_idx = list(range(len(MS))); ext_idx = list(range(ALLMEM.shape[0]))
    t0 = time.time(); res = []
    for w in (0.50, 0.54, 0.58, 0.62):
        for a in (0.2, 0.3, 0.4, 0.5):
            for k in (8, 16, 24, 29, 40, 60, 80):
                if k > len(ext_idx): continue
                ro = ev(old_idx, w, a, min(k, len(MS)), "robust")
                re = ev(ext_idx, w, a, k, "robust")
                res.append({"pool": "old", **ro}); res.append({"pool": "ext", **re})
    print("evaluated %d arms in %.0fs" % (len(res), time.time()-t0))
    for pool in ("old", "ext"):
        rr = [r for r in res if r["pool"] == pool and r["disp"] <= 0.048 and all(int(x) >= 9 for x in r["neg"].split("/"))]
        rr.sort(key=lambda r: -r["g3"])
        print("=== %s pool best5 by g3:" % pool)
        for r in rr[:5]:
            print("  w%.2f a%.2f k%d disp %.4f sel %+.5f db %+.5f g3 %+.5f neg %s" % (
                r["w"], r["a"], r["k"], r["disp"], r["sel"], r["db"], r["g3"], r["neg"]))
    json.dump(res, open(Z/"research/newpool/eval_ext.json", "w", encoding="utf-8"), ensure_ascii=False)

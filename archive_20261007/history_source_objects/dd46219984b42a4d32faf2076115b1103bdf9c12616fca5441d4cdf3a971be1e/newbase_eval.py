"""newbase_eval: evaluate the RETRAINED-expert base (current environment) inside the verified fold protocol.
seeds = all d16 retrained seeds present; NEWM6 = mean of their fold arrays.
For each (w,a): P = w*MDV + (1-w)*NEWM6 ; pred = (1-a)*P + a*pool_mean(top-k by robust rule).
Reports MAE vs T2=0.5*MDV+0.5*M6, sel, disp, and the implied score gain (shape transfer 0.314)."""
import sys, glob
sys.path.insert(0, r"Z:\driver")
import numpy as np
import verified_eval as VE
from _common import load_all
Z = __import__("pathlib").Path("Z:/")
MS, M6, MEM, MDV, PARTS = VE._build()
y = VE.y; SUB = VE.SUB
FL = ("dev0", "dev1", "dev2")
_X, _n2, _Y, _pt, _cv, _folds, _n = load_all()
FO = {f: np.asarray(_folds[f]["valid"]) for f in FL}
FC = np.full(_n, -1); POS = np.full(_n, -1)
for ci, f in enumerate(FL): FC[FO[f]] = ci; POS[FO[f]] = np.arange(len(FO[f]))
def fa(arrs):
    o = np.zeros(len(SUB))
    for ci, f in enumerate(FL):
        m = FC[SUB] == ci; o[m] = arrs[f][POS[SUB[m]]]
    return o
def newrow(seed, tag="d16"):
    d = {}
    for f in FL:
        p = Z/"research/newpool2/pool"/("%s__%d__%s.npz" % (tag, seed, f))
        if not p.exists(): return None
        with np.load(p) as z: a = z["time"]
        if len(a) != len(FO[f]): return None
        d[f] = a
    return fa(d)
SEEDS = [260940, 260941, 260942, 260943, 260927] + [260944+ i for i in range(12)]
ROWS = {}
for s in SEEDS:
    r = newrow(s)
    if r is not None: ROWS[s] = r
print("retrained seeds available:", sorted(ROWS))
NEWM6 = np.mean(np.stack(list(ROWS.values())), 0)
yb = y[SUB]
print("MAE shipped base6 %.4f | new(N=%d) %.4f | delta %+.4f" % (
    np.abs(yb-M6).mean(), len(ROWS), np.abs(yb-NEWM6).mean(), np.abs(yb-NEWM6).mean()-np.abs(yb-M6).mean()))
T2 = 0.5*MDV + 0.5*M6
def ev(w, a, k):
    P = w*MDV + (1-w)*NEWM6
    b = {1: [], 2: [], 3: []}; tot = {1: [], 2: [], 3: []}; disp = 0.0; sel = {1: [], 2: [], 3: []}
    for bucket, va, tr in PARTS:
        parts = np.array_split(np.arange(tr.sum()), 3)
        r = np.abs(MEM[:, tr]-y[SUB][tr])
        worst = np.max([r[:, p].mean(1) for p in parts], axis=0)
        pick = np.argsort(worst)[:k]
        agg = MEM[pick].mean(0)
        pred = (1-a)*P + a*agg
        pred = pred - float(np.mean(pred[tr]-P[tr]))
        disp = max(disp, abs(float(np.mean(pred[va]-P[va]))))
        sel[bucket].append(float((np.abs(y[SUB][va]-pred[va]) - np.abs(y[SUB][va]-P[va])).mean()))
        tot[bucket].append(float((np.abs(y[SUB][va]-pred[va]) - np.abs(y[SUB][va]-T2[va])).mean()))
    o = {"w": w, "a": a, "k": k, "disp": disp,
         "sel": float(np.mean(sel[1])), "conf": float(np.mean(sel[2])), "test": float(np.mean(sel[3])),
         "total": float(np.mean(tot[1])), "total_conf": float(np.mean(tot[2])), "total_test": float(np.mean(tot[3]))}
    o["neg"] = "%d/%d/%d" % (sum(1 for x in tot[1] if x < 0), sum(1 for x in tot[2] if x < 0), sum(1 for x in tot[3] if x < 0))
    o["gain"] = 0.1243*(-o["total"])  # alpha=0.314 shape transfer applied to the change vs T2
    return o
if __name__ == "__main__":
    print("%-22s %8s %9s %9s %9s %9s %8s" % ("arm", "disp", "sel", "total", "tot_conf", "tot_test", "gain"))
    for w in (0.50, 0.58, 0.66):
        for a in (0.0, 0.2, 0.3, 0.4):
            o = ev(w, a, 29)
            print("w%.2f a%.2f k29   disp %.4f sel %+.5f total %+.5f (%.5f/%.5f) neg %s gain %+.5f" % (
                o["w"], o["a"], o["disp"], o["sel"], o["total"], o["total_conf"], o["total_test"], o["neg"], o["gain"]))
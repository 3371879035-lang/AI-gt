"""Cross-world scoring (Dream-RSI step 2) + synthesise level-neutral augmented candidates, then three-level gate."""
import sys, json, time, glob
sys.path.insert(0, r"Z:\driver")
from _common import *
import numpy as np
Z = Path("Z:/"); ROOT = Z/"research"/"dream_worlds"; LOGF = Z/"logs"/"world_eval.out.txt"
def say(m):
    s = "[%s] %s" % (time.strftime("%H:%M:%S"), m); print(s, flush=True)
    with LOGF.open("a", encoding="utf-8") as fh: fh.write(s+"\n")
X, names, Y, parent_t, cover, folds, n = load_all()
y = Y[:, 1]; FL = ("dev0","dev1","dev2")
B6 = [("base", s) for s in (260927,260928,260931,260932,260933,260934)]
P = {f: np.stack([t_of(t, s, f) for t, s in B6]).mean(0) for f in FL}
W = {}
for f in FL:
    for p in glob.glob(str(ROOT/"pool") + ("/*__%s.npz" % f)):
        tag = Path(p).name.split("__")[0]
        with np.load(p) as z: W[(tag, f)] = z["time"]
worlds = sorted({k[0] for k in W})
say("world members loaded: %d worlds x 3 folds = %d arrays" % (len(worlds), len(W)))
# cross-world consistency: per-world fold deltas vs parent
report = []
for w in worlds:
    ds = []
    for f in FL:
        a = W[(w, f)]; ds.append(float((np.abs(y[np.asarray(folds[f]['valid'])]-a) - np.abs(y[np.asarray(folds[f]['valid'])]-P[f])).mean()))
    report.append((float(np.mean(ds)), sum(1 for d in ds if d < 0), w, ds))
    say("world %-9s pooled delta %+.5f s  (helps %d/3 folds)" % (w, report[-1][0], report[-1][1]))
report.sort()
stable = [w for pooled, hits, w, ds in report if hits >= 2 and pooled < 0]
say("cross-world stable worlds: %s" % (stable if stable else "NONE"))
if stable:
    SUB = np.where(np.isfinite(parent_t))[0]
    fc = np.full(n, -1); po = np.full(n, -1)
    for ci, f in enumerate(FL):
        fi = np.asarray(folds[f]["valid"]); fc[fi] = ci; po[fi] = np.arange(len(fi))
    def full_world(w):
        o = np.zeros(len(SUB))
        for ci, f in enumerate(FL):
            m = fc[SUB] == ci; o[m] = W[(w, f)][po[SUB][m]]
        return o
    MW = np.stack([full_world(w) for w in stable])
    Ysub = y[SUB]; Psub = parent_t[SUB]
    res = []
    for a in (0.2, 0.3, 0.4, 0.5):
        b = {1: [], 2: [], 3: []}; lv = 0.0
        for seed in range(1, 7):
            bucket = 1 if seed <= 2 else (2 if seed <= 4 else 3)
            order = SUB[np.random.RandomState(seed).permutation(len(SUB))]
            for i in range(5):
                va_i = order[i::5]; tr_i = np.setdiff1d(SUB, va_i)
                va = np.isin(SUB, va_i); tr = np.isin(SUB, tr_i)
                sc = np.abs(MW[:, tr]-Ysub[tr]).mean(1); pick = np.argsort(sc)[:max(2, min(len(stable), 4))]
                C = MW[pick].mean(0)
                pred = (1-a)*Psub + a*C
                pred = pred - float(np.mean(pred[tr]-Psub[tr]))
                lv = max(lv, abs(float(np.mean(pred[va]-Psub[va]))))
                d = np.abs(Ysub[va]-pred[va]) - np.abs(Ysub[va]-Psub[va]); b[bucket].append(float(d.mean()))
        r = {"arm": "world_a%.1f_n%d" % (a, len(stable)), "alpha": a, "level": lv,
             "sel_neg": int(sum(1 for x in b[1] if x<0)), "sel_mean": float(np.mean(b[1])),
             "conf_neg": int(sum(1 for x in b[2] if x<0)), "conf_mean": float(np.mean(b[2])),
             "test_neg": int(sum(1 for x in b[3] if x<0)), "test_mean": float(np.mean(b[3]))}
        r["gate"] = bool(r["sel_neg"]>=8 and r["conf_neg"]>=8 and r["test_neg"]>=8 and lv<0.01)
        r["meets_S4"] = bool(r["gate"] and r["sel_mean"]<=-0.05 and r["conf_mean"]<=-0.05 and r["test_mean"]<=-0.05)
        res.append(r)
        say("%-16s sel %d/10 (%+.5f) conf %d/10 (%+.5f) TEST %d/10 (%+.5f) level %.4f gate=%s S4=%s" % (
            r["arm"], r["sel_neg"], r["sel_mean"], r["conf_neg"], r["conf_mean"], r["test_neg"], r["test_mean"], lv, r["gate"], r["meets_S4"]))
    with (ROOT/"world_eval_ledger.jsonl").open("a", encoding="utf-8") as fh:
        for r in res: fh.write(json.dumps(r)+"\n")
    say("DONE: %d configs, gate=%d, S4=%d" % (len(res), sum(1 for r in res if r["gate"]), sum(1 for r in res if r["meets_S4"])))
else:
    say("no stable world -> per RRSI, switch world family instead of re-tuning alpha")
with (ROOT/"world_report.json").open("w", encoding="utf-8") as fh:
    json.dump([{"world": w, "pooled": p, "helps": h, "per_fold": ds} for p, h, w, ds in report], fh, indent=1)

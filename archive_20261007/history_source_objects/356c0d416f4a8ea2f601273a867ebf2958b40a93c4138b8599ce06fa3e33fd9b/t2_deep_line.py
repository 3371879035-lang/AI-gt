"""T2 deep-dive, LEVEL-NEUTRAL: add existing pool members to the six seeds, but remove the mean level shift
(the V-law penalty that killed union29/med/A4) before scoring. Gate: 8/10 + 5/5 partitions improve."""
import sys, json, time
sys.path.insert(0, r"Z:\driver")
from _common import *
Z = Path("Z:/"); ROOT = Z/"research"/"overnight_rs"; LOGF = Z/"logs"/"t2_deep.out.txt"
def say(m):
    s = "[%s] %s" % (time.strftime("%H:%M:%S"), m); print(s, flush=True)
    with LOGF.open("a", encoding="utf-8") as fh: fh.write(s+"\n")
X, names, Y, parent_t, cover, folds, n = load_all()
mem = json.loads((Z/"research"/"lineUnion"/"T5_union29_kit"/"model"/"members.json").read_text(encoding="utf-8"))
MS = [(m["tag"], m["seed"]) for m in mem]
B6 = [("base", s) for s in (260927,260928,260931,260932,260933,260934)]
PM = np.full((n, len(MS)), np.nan)
for f in ("dev0","dev1","dev2"):
    va = np.asarray(folds[f]["valid"])
    for j,(t,s) in enumerate(MS):
        q = t_of(t,s,f)
        if q is not None: PM[va, j] = q
SUB = np.where(np.isfinite(parent_t) & np.isfinite(PM).all(1))[0]
say("T2-deep (level-neutral) start: SUB=%d rows, pool=%d members, six-seed parent" % (len(SUB), len(MS)))
y = Y[:,1]
for k in (1, 3, 6, 12):
    sel, conf = [], []
    for seed in (1,2,3):
        order = SUB[np.random.RandomState(seed).permutation(len(SUB))]
        for i in range(5):
            va = order[i::5]; tr = np.setdiff1d(SUB, va)
            mae = np.abs(PM[tr]-y[tr,None]).mean(0)
            pick = np.argsort(mae)[:k]
            pool_tr = (parent_t[tr]*6 + PM[tr][:,pick].sum(1))/(6+k)
            pool_va = (parent_t[va]*6 + PM[va][:,pick].sum(1))/(6+k)
            lvl = float(np.mean(pool_tr - parent_t[tr]))          # level shift measured on TRAIN only
            T = pool_va - lvl                                      # level-neutral candidate
            d = np.abs(y[va]-T) - np.abs(y[va]-parent_t[va])
            (sel if seed < 3 else conf).append(float(d.mean()))
    r = {"arm": "add%d_levelneutral" % k, "sel_mean": float(np.mean(sel)), "sel_neg": int(sum(1 for x in sel if x<0)),
         "conf_mean": float(np.mean(conf)), "conf_neg": int(sum(1 for x in conf if x<0))}
    r["gate"] = bool(r["sel_neg"]>=8 and r["conf_neg"]==5)
    say("k=%2d sel %d/10 (%+.5f) conf %d/5 (%+.5f) gate=%s" % (k, r["sel_neg"], r["sel_mean"], r["conf_neg"], r["conf_mean"], r["gate"]))
    with (ROOT/"t2_deep_ledger.jsonl").open("a", encoding="utf-8") as fh: fh.write(json.dumps(r)+"\n")
say("T2-DEEP done")

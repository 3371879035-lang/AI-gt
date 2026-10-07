"""Next pre-registered family: bagged RBF-kernel correction on the TIME residual vs the six-seed parent.
Same 15-partition gate (select 10 / confirm 5, 8/10 + 5/5 + |level|<0.01s)."""
import sys, json, math, time
sys.path.insert(0, r"Z:\driver")
from _common import *
Z = Path("Z:/"); ROOT = Z/"research"/"overnight_rs"; ROOT.mkdir(parents=True, exist_ok=True)
LOGF = Z/"logs"/"time_kernel.out.txt"
def say(m):
    s = "[%s] %s" % (time.strftime("%H:%M:%S"), m); print(s, flush=True)
    with LOGF.open("a", encoding="utf-8") as fh: fh.write(s+"\n")
X, names, Y, parent_t, cover, folds, n = load_all()
SUB = np.where(cover)[0]
def rbf(A, B, s2):
    d2 = ((A[:, None, :]-B[None, :, :])**2).sum(-1); return np.exp(-d2/(2.0*s2))
say("TIME-KERNEL start: bagged RBF correction on log-Time residual vs six-seed parent")
recs = []
for w in (0.3, 0.5, 0.7):
    sel, conf = [], []
    for seed in (1, 2, 3):
        order = SUB[np.random.RandomState(seed).permutation(len(SUB))]
        for k in range(5):
            va = order[k::5]; tr = np.setdiff1d(SUB, va)
            mu, sd = X[tr].mean(0), X[tr].std(0)+1e-9
            Atr, Ava = (X[tr]-mu)/sd, (X[va]-mu)/sd
            res = np.log(Y[tr, 1])-np.log(parent_t[tr])
            sub = Atr[np.random.RandomState(seed).choice(len(tr), min(400, len(tr)), replace=False)]
            d2 = ((sub[:, None, :]-sub[None, :, :])**2).sum(-1); s2 = float(np.median(d2[d2 > 0]))+1e-9
            rng = np.random.RandomState(9000+seed); preds = []
            for b in range(12):
                sl = rng.choice(len(tr), int(0.8*len(tr)), replace=True)
                K = rbf(Atr[sl], Atr[sl], s2)
                al = np.linalg.solve(K+np.eye(len(sl)), res[sl])
                preds.append(rbf(Atr[sl], Ava, s2).T @ al)
            T = parent_t[va]*np.exp(w*np.mean(preds, axis=0))
            d = np.abs(Y[va, 1]-T)-np.abs(Y[va, 1]-parent_t[va])
            (sel if seed < 3 else conf).append(float(d.mean()))
    rec = {"arm": "time_bagged_rbf_w%.1f" % w, "sel_mean": float(np.mean(sel)), "sel_neg": int(sum(1 for x in sel if x < 0)),
           "conf_mean": float(np.mean(conf)), "conf_neg": int(sum(1 for x in conf if x < 0))}
    rec["level"] = float(level)
    rec["gate"] = bool(rec["sel_neg"] >= 8 and rec["conf_neg"] == 5 and abs(float(level)) < 0.01 and rec.get("baseline") == "v20y_pipeline")
    recs.append(rec); say("w=%.1f sel %d/10 (%+.6f) conf %d/5 (%+.6f) gate=%s" % (w, rec["sel_neg"], rec["sel_mean"], rec["conf_neg"], rec["conf_mean"], rec["gate"]))
with (ROOT/"time_kernel_ledger.jsonl").open("a", encoding="utf-8") as fh:
    for r in recs: fh.write(json.dumps(r)+"\n")
say("TIME-KERNEL done")

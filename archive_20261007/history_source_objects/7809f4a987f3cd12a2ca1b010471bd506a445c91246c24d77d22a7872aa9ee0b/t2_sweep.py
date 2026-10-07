"""Parallel sweep around the only gate-passing family (level-neutral T2 augmentation).
Configs: k in {4,8,12,16,23} x member-selection in {mae, robust(worst-fold)}. 15-partition gate."""
import sys, json, time, multiprocessing as mp
sys.path.insert(0, r"Z:\driver")
from _common import *
Z = Path("Z:/"); ROOT = Z/"research"/"overnight_rs"; LOGF = Z/"logs"/"t2_sweep.out.txt"
def say(m):
    s = "[%s] %s" % (time.strftime("%H:%M:%S"), m); print(s, flush=True)
    with LOGF.open("a", encoding="utf-8") as fh: fh.write(s+"\n")
X, names, Y, parent_t, cover, folds, n = load_all()
mem = json.loads((Z/"research"/"lineUnion"/"T5_union29_kit"/"model"/"members.json").read_text(encoding="utf-8"))
MS = [(m["tag"], m["seed"]) for m in mem]
PM = np.full((n, len(MS)), np.nan)
for f in ("dev0", "dev1", "dev2"):
    va = np.asarray(folds[f]["valid"])
    for j, (t, s) in enumerate(MS):
        q = t_of(t, s, f)
        if q is not None: PM[va, j] = q
SUB = np.where(np.isfinite(parent_t) & np.isfinite(PM).all(1))[0]
y = Y[:, 1]
def run(cfg):
    k, crit = cfg
    sel, conf = [], []
    for seed in (1, 2, 3):
        order = SUB[np.random.RandomState(seed).permutation(len(SUB))]
        for i in range(5):
            va = order[i::5]; tr = np.setdiff1d(SUB, va)
            if crit == "mae":
                score = np.abs(PM[tr]-y[tr, None]).mean(0)
            else:
                part = np.array_split(np.arange(len(tr)), 3)
                m = np.stack([np.abs(PM[tr][p]-y[tr][p, None]).mean(0) for p in part])
                score = m.max(0)
            pick = np.argsort(score)[:k]
            ptr = (parent_t[tr]*6 + PM[tr][:, pick].sum(1))/(6+k)
            pva = (parent_t[va]*6 + PM[va][:, pick].sum(1))/(6+k)
            lvl = float(np.mean(ptr-parent_t[tr]))
            d = np.abs(y[va]-(pva-lvl)) - np.abs(y[va]-parent_t[va])
            (sel if seed < 3 else conf).append(float(d.mean()))
    r = {"arm": "k%d_%s" % (k, crit), "k": k, "crit": crit, "sel_neg": int(sum(1 for x in sel if x < 0)),
         "sel_mean": float(np.mean(sel)), "conf_neg": int(sum(1 for x in conf if x < 0)), "conf_mean": float(np.mean(conf))}
    r["gate"] = bool(r["sel_neg"] >= 8 and r["conf_neg"] == 5)
    return r
if __name__ == "__main__":
    cfgs = [(k, c) for c in ("mae", "robust") for k in (4, 8, 12, 16, 23)]
    say("T2-LN sweep start: %d configs x 15 partitions, level-neutral, parallel" % len(cfgs))
    with mp.Pool(min(5, len(cfgs))) as pool:
        res = pool.map(run, cfgs)
    for r in res:
        say("%-12s sel %2d/10 (%+.5f) conf %d/5 (%+.5f) gate=%s" % (r["arm"], r["sel_neg"], r["sel_mean"], r["conf_neg"], r["conf_mean"], r["gate"]))
    best = min(res, key=lambda r: r["sel_mean"])
    say("BEST: %s sel=%+.5f conf=%+.5f gate=%s" % (best["arm"], best["sel_mean"], best["conf_mean"], best["gate"]))
    with (ROOT/"t2_sweep_ledger.jsonl").open("a", encoding="utf-8") as fh:
        for r in res: fh.write(json.dumps(r)+"\n")
    say("T2-LN sweep done")

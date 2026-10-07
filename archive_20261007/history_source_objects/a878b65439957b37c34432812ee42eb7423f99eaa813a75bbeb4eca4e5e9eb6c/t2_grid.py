"""Full parallel grid: level-neutral T2 augmentation. alpha x k x selection criterion.
alpha = weight given to the pool members (rest stays the six-seed parent). 15 partitions per config."""
import sys, json, time, multiprocessing as mp
sys.path.insert(0, r"Z:\driver")
from _common import *
Z = Path("Z:/"); ROOT = Z/"research"/"overnight_rs"; LOGF = Z/"logs"/"t2_grid.out.txt"
def say(m):
    s = "[%s] %s" % (time.strftime("%H:%M:%S"), m); print(s, flush=True)
    with LOGF.open("a", encoding="utf-8") as fh: fh.write(s+"\n")
X, names, Y, parent_t, cover, folds, n = load_all()
mem = json.loads((Z/"research"/"lineUnion"/"T5_union29_kit"/"model"/"members.json").read_text(encoding="utf-8"))
MS = [(m["tag"], m["seed"]) for m in mem]
PM = np.full((n, len(MS)), np.nan)
for f in ("dev0","dev1","dev2"):
    va = np.asarray(folds[f]["valid"])
    for j,(t,s) in enumerate(MS):
        q = t_of(t,s,f)
        if q is not None: PM[va, j] = q
SUB = np.where(np.isfinite(parent_t) & np.isfinite(PM).all(1))[0]
y = Y[:,1]
def run(cfg):
    a, k, crit = cfg
    sel, conf = [], []
    for seed in (1,2,3):
        order = SUB[np.random.RandomState(seed).permutation(len(SUB))]
        for i in range(5):
            va = order[i::5]; tr = np.setdiff1d(SUB, va)
            if crit == "mae": score = np.abs(PM[tr]-y[tr,None]).mean(0)
            else:
                parts = np.array_split(np.arange(len(tr)), 3)
                score = np.stack([np.abs(PM[tr][p]-y[tr][p,None]).mean(0) for p in parts]).max(0)
            pick = np.argsort(score)[:k]
            ptr = (1-a)*parent_t[tr] + a*PM[tr][:,pick].mean(1)
            pva = (1-a)*parent_t[va] + a*PM[va][:,pick].mean(1)
            lvl = float(np.mean(ptr-parent_t[tr]))
            d = np.abs(y[va]-(pva-lvl)) - np.abs(y[va]-parent_t[va])
            (sel if seed < 3 else conf).append(float(d.mean()))
    r = {"arm": "a%.1f_k%d_%s" % (a,k,crit), "alpha": a, "k": k, "crit": crit,
         "sel_neg": int(sum(1 for x in sel if x<0)), "sel_mean": float(np.mean(sel)),
         "conf_neg": int(sum(1 for x in conf if x<0)), "conf_mean": float(np.mean(conf))}
    r["gate"] = bool(r["sel_neg"]>=8 and r["conf_neg"]==5)
    return r
if __name__ == "__main__":
    cfgs = [(a,k,c) for a in (0.1,0.2,0.3,0.4,0.5) for k in (4,8,12,16,23) for c in ("mae","robust")]
    N = max(2, (os.cpu_count() or 4) - 1)
    say("GRID start: %d configs, %d workers" % (len(cfgs), N))
    with mp.Pool(N) as pool: res = pool.map(run, cfgs)
    res.sort(key=lambda r: r["sel_mean"])
    for r in res[:12]:
        say("%-16s sel %2d/10 (%+.5f) conf %d/5 (%+.5f) gate=%s" % (r["arm"], r["sel_neg"], r["sel_mean"], r["conf_neg"], r["conf_mean"], r["gate"]))
    say("passed gate: %d / %d" % (sum(1 for r in res if r["gate"]), len(res)))
    with (ROOT/"t2_grid_ledger.jsonl").open("a", encoding="utf-8") as fh:
        for r in res: fh.write(json.dumps(r)+"\n")
    say("GRID done")

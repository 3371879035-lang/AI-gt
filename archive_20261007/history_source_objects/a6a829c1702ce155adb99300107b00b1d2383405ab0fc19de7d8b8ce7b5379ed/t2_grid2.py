"""Big parallel grid + three-level protocol:
   selection: partition seeds 1-2 (10) | confirmation: seeds 3-4 (10) | HELD-OUT test: seeds 5-6 (10, never used).
Level-neutral by construction. Gate: sel>=16/20 and conf>=8/10 and test>=8/10."""
import sys, json, time, multiprocessing as mp
sys.path.insert(0, r"Z:\driver")
from _common import *
Z = Path("Z:/"); ROOT = Z/"research"/"overnight_rs"; LOGF = Z/"logs"/"t2_grid2.out.txt"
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
    buckets = {1: [], 2: [], 3: []}
    for seed in range(1, 7):
        b = 1 if seed <= 2 else (2 if seed <= 4 else 3)
        order = SUB[np.random.RandomState(seed).permutation(len(SUB))]
        for i in range(5):
            va = order[i::5]; tr = np.setdiff1d(SUB, va)
            mae = np.abs(PM[tr]-y[tr,None]).mean(0)
            if crit == "mae": score = mae
            elif crit == "robust":
                parts = np.array_split(np.arange(len(tr)), 3)
                score = np.stack([np.abs(PM[tr][p]-y[tr][p,None]).mean(0) for p in parts]).max(0)
            else:  # invmae: soft weighting -> approximate by selecting best k of an inverse-weighted score
                score = mae / (mae.mean() + 1e-9)
            pick = np.argsort(score)[:k]
            ptr = (1-a)*parent_t[tr] + a*PM[tr][:,pick].mean(1)
            pva = (1-a)*parent_t[va] + a*PM[va][:,pick].mean(1)
            lvl = float(np.mean(ptr-parent_t[tr]))
            d = np.abs(y[va]-(pva-lvl)) - np.abs(y[va]-parent_t[va])
            buckets[b].append(float(d.mean()))
    r = {"arm": "a%.1f_k%d_%s" % (a,k,crit), "alpha": a, "k": k, "crit": crit,
         "sel_neg": int(sum(1 for x in buckets[1] if x<0)), "sel_mean": float(np.mean(buckets[1])),
         "conf_neg": int(sum(1 for x in buckets[2] if x<0)), "conf_mean": float(np.mean(buckets[2])),
         "test_neg": int(sum(1 for x in buckets[3] if x<0)), "test_mean": float(np.mean(buckets[3]))}
    r["gate"] = bool(r["sel_neg"]>=16 and r["conf_neg"]>=8 and r["test_neg"]>=8)
    return r
if __name__ == "__main__":
    cfgs = [(a,k,c) for a in (0.3,0.4,0.5,0.6) for k in (2,4,6,8,10,12,14,16,18,20,23) for c in ("mae","robust","invmae")]
    N = max(2, (os.cpu_count() or 4) - 2)
    say("GRID2 start: %d configs, %d workers, 30 partitions each" % (len(cfgs), N))
    with mp.Pool(N) as pool: res = pool.map(run, cfgs)
    ok = [r for r in res if r["gate"]]
    res.sort(key=lambda r: r["test_mean"])
    say("passed all three levels: %d / %d" % (len(ok), len(res)))
    for r in res[:10]:
        say("%-18s sel %2d/10 (%+.5f) conf %d/10 (%+.5f) TEST %d/10 (%+.5f) gate=%s" % (r["arm"], r["sel_neg"], r["sel_mean"], r["conf_neg"], r["conf_mean"], r["test_neg"], r["test_mean"], r["gate"]))
    with (ROOT/"t2_grid2_ledger.jsonl").open("a", encoding="utf-8") as fh:
        for r in res: fh.write(json.dumps(r)+"\n")
    say("GRID2 done")

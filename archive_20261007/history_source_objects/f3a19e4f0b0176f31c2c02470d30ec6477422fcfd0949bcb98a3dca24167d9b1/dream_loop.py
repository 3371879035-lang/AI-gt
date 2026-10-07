"""Dream-RSI / RRSI style structure exploration, standalone-base form (NOT a correction on T2).
Mutation space: feature subset x product-interaction pairs x loss. Model class: HistGradientBoosting.
Protocol: 15 partitions; select on seeds 1-2 (10), confirm on seed 3 (5). Gate: >=8/10 and 5/5 better
than the six-seed parent, and level-neutral (|mean shift| < 0.01 s). Edit history = ledger with hashes.
Usage: python dream_loop.py <squared_error|absolute_error> [generations]
"""
import os, sys, json, time, hashlib, csv
from pathlib import Path
import numpy as np
Z = Path("Z:/"); REPO = Z/"repro_repo"
ROOT = Z/"research"/"dream_loop"; ROOT.mkdir(parents=True, exist_ok=True)
LOSS = sys.argv[1] if len(sys.argv) > 1 else "absolute_error"
GENS = int(sys.argv[2]) if len(sys.argv) > 2 else 8
TAG = LOSS.split("_")[0]
LEDGER = ROOT/("ledger_%s.jsonl" % TAG)
LOGF = Z/"logs"/("dream_%s.out.txt" % TAG)
def say(m):
    s = "[%s] %s" % (time.strftime("%H:%M:%S"), m); print(s, flush=True)
    with LOGF.open("a", encoding="utf-8") as fh: fh.write(s+"\n")
POOLS = [Z/"research"/"overnight_20260929_new"/"pool", Path("X:/research/overnight_20260929/pool"), Z/"research"/"a4"/"pool", Z/"research"/"a3"/"pool"]
def t_of(tag, seed, fold):
    q = "%s__%s__%s.npz" % (tag, seed, fold)
    for p in POOLS:
        if (p/q).exists():
            with np.load(p/q) as z: return z["time"]
    return None
with (REPO/"work/v20y_final_20260926/data/train_samples.csv").open(encoding="utf-8-sig", newline="") as fh:
    Y = np.array([[float(r["tap_iron"]), float(r["tap_time_len"])] for r in csv.DictReader(fh)])
names = (REPO/"work/v20y_final_20260926/data/train_features.csv").read_text(encoding="utf-8").splitlines()[0].split(",")[1:]
X = np.genfromtxt(REPO/"work/v20y_final_20260926/data/train_features.csv", delimiter=",", dtype=float, skip_header=1)[:, 1:]
idx = {n: i for i, n in enumerate(names)}
folds = {}
for f, src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
               ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
               ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    folds[f] = json.loads((REPO/src).read_text(encoding="utf-8"))["fold"]
n = len(Y); parent = np.full(n, np.nan); cover = np.zeros(n, bool)
B6 = [("base", s) for s in (260927,260928,260931,260932,260933,260934)]
for f in ("dev0","dev1","dev2"):
    va = np.asarray(folds[f]["valid"]); parent[va] = np.stack([t_of(t, s, f) for t, s in B6]).mean(0); cover[va] = True
SUB = np.where(cover)[0]
PAIRS = [("coal_rate","all_quality"),("lower_press_diff","coke_rate"),("upper_press_diff","coke_rate"),
         ("total_press_diff","coal_rate"),("total_press_diff","air_press_ratio"),("coke_rate","air_press_ratio"),
         ("furnace_throat_temp","coke_rate"),("hot_air_temp","coal_rate"),("lower_press_diff","air_press_ratio"),
         ("upper_press_diff","air_press_ratio"),("cold_air_press","hot_air_press"),("furnace_top_press","hot_air_press")]
def design(mut, Xtr, Xva, mu=None, sd=None):
    # RRSI constraint: an interaction may not reference a feature outside the subset
    need = [x for pr in mut["pairs"] for x in pr]
    for x in need:
        if x not in mut["feats"]: mut["feats"].append(x)
    cols = [idx[f] for f in mut["feats"]]
    if mu is None: mu, sd = Xtr[:, cols].mean(0), Xtr[:, cols].std(0)+1e-9
    Atr = (Xtr[:, cols]-mu)/sd; Ava = (Xva[:, cols]-mu)/sd
    out_tr, out_va = [Atr], [Ava]
    for a, b in mut["pairs"]:
        pa = ((Xtr[:, idx[a]]-mu[mut["feats"].index(a)])/sd[mut["feats"].index(a)])*((Xtr[:, idx[b]]-mu[mut["feats"].index(b)])/sd[mut["feats"].index(b)])
        pb = ((Xva[:, idx[a]]-mu[mut["feats"].index(a)])/sd[mut["feats"].index(a)])*((Xva[:, idx[b]]-mu[mut["feats"].index(b)])/sd[mut["feats"].index(b)])
        out_tr.append(pa[:, None]); out_va.append(pb[:, None])
    return np.hstack(out_tr), np.hstack(out_va)
def evaluate(mut):
    key = json.dumps(mut, sort_keys=True); h = hashlib.sha256(key.encode()).hexdigest()[:16]
    if LEDGER.exists():
        for ln in LEDGER.read_text(encoding="utf-8").splitlines():
            r = json.loads(ln)
            if r["key"] == key: return r
    from sklearn.ensemble import HistGradientBoostingRegressor
    sel, conf, level = [], [], 0.0
    for seed in (1, 2, 3):
        order = SUB[np.random.RandomState(seed).permutation(len(SUB))]
        for k in range(5):
            va = order[k::5]; tr = np.setdiff1d(SUB, va)
            Atr, Ava = design(mut, X[tr], X[va])
            m = HistGradientBoostingRegressor(loss=LOSS, max_iter=250, learning_rate=0.06, random_state=7)
            m.fit(Atr, Y[tr, 1]); T = m.predict(Ava)
            d = np.abs(Y[va, 1]-T)-np.abs(Y[va, 1]-parent[va])
            level = max(level, abs(float(np.mean(T-parent[va]))))
            (sel if seed < 3 else conf).append(float(d.mean()))
    rec = {"key": key, "hash": h, "mut": mut, "sel_mean": float(np.mean(sel)), "sel_neg": int(sum(1 for x in sel if x < 0)),
           "conf_mean": float(np.mean(conf)), "conf_neg": int(sum(1 for x in conf if x < 0)), "level": float(level)}
    rec["gate"] = bool(rec["sel_neg"] >= 8 and rec["conf_neg"] == 5 and rec["level"] < 0.01)
    with LEDGER.open("a", encoding="utf-8") as fh: fh.write(json.dumps(rec, ensure_ascii=False)+"\n")
    return rec
def mutate(mut, rng):
    m = {"feats": list(mut["feats"]), "pairs": list(mut["pairs"])}
    r = rng.rand()
    if r < 0.45 and len(m["feats"]) > 5:
        m["feats"].remove(m["feats"][rng.randint(len(m["feats"]))])
    elif r < 0.8 and len(m["feats"]) < len(names):
        c = names[rng.randint(len(names))]
        if c not in m["feats"] and (c in m["feats"] + [p for pr in m["pairs"] for p in pr] or True): m["feats"].append(c)
    else:
        p = PAIRS[rng.randint(len(PAIRS))]
        if all(x in m["feats"] for x in p) and p not in m["pairs"] and len(m["pairs"]) < 4: m["pairs"].append(p)
    m["feats"] = [f for f in dict.fromkeys(m["feats"])]
    m["pairs"] = [tuple(p) for p in m["pairs"]]
    return m
say("DREAM loop start loss=%s gens=%d | select 10 / confirm 5 | gate 8/10 + 5/5 + level<0.01s" % (LOSS, GENS))
rng = np.random.RandomState(20260930)
seed_muts = [{"feats": list(names), "pairs": []},
             {"feats": [n for n in names if "press" in n]+["coke_rate","coal_rate","all_quality"], "pairs": [("coal_rate","all_quality"),("lower_press_diff","coke_rate"),("upper_press_diff","coke_rate")]},
             {"feats": ["total_press_diff","upper_press_diff","lower_press_diff","furnace_throat_temp","hot_air_temp","coal_rate","all_quality","air_press_ratio","coke_rate"], "pairs": []}]
queue = list(seed_muts); best = None
for gen in range(GENS):
    if time.strftime("%H:%M") > "09:00": break
    done = 0
    while queue and done < 16:
        rec = evaluate(queue.pop(0)); done += 1
        if best is None or rec["sel_mean"] < best["sel_mean"]: best = rec
        if rec["gate"]: say("GATE PASS gen%d hash=%s sel=%+.4f conf=%+.4f feats=%d pairs=%d" % (gen, rec["hash"], rec["sel_mean"], rec["conf_mean"], len(rec["mut"]["feats"]), len(rec["mut"]["pairs"])))
    top = sorted([json.loads(l) for l in LEDGER.read_text(encoding="utf-8").splitlines()], key=lambda r: r["sel_mean"])[:3]
    say("gen%d: %d evaluated total | best sel=%+.4f conf=%+.4f | top %s" % (gen, len(LEDGER.read_text(encoding="utf-8").splitlines()), best["sel_mean"], best["conf_mean"], [t["hash"] for t in top]))
    for t in top:
        for _ in range(4): queue.append(mutate(t["mut"], rng))
say("DREAM loop done loss=%s best=%s" % (LOSS, json.dumps({"sel": best["sel_mean"], "conf": best["conf_mean"], "hash": best["hash"]}, ensure_ascii=False)))

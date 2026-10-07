"""Overnight unattended run: Dream-RSI style structure search with RRSI-style edit history.
Protocol: 15 partitions (5 folds x 3 seeds) over the 2065 rows that have a stitched six-seed parent.
No-overfit rule: mutations are SELECTED on seeds 1-2 partitions only; seed-3 partitions are CONFIRMATION.
Gate: selection >=8/10 better AND confirmation 5/5 better AND |mean level shift| < 0.01 s.
Usage: python overnight_rs.py <time|iron>
"""
import sys, os, json, math, time, hashlib, csv
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k] = "1"
from pathlib import Path
import numpy as np
Z = Path("Z:/"); REPO = Z/"repro_repo"
ROOT = Z/"research"/"overnight_rs"; ROOT.mkdir(parents=True, exist_ok=True)
POOLS = [Z/"research"/"overnight_20260929_new"/"pool", Path("X:/research/overnight_20260929/pool"), Z/"research"/"a4"/"pool", Z/"research"/"a3"/"pool"]
LINE = sys.argv[1] if len(sys.argv) > 1 else "time"
LEDGER = ROOT/(LINE+"_ledger.jsonl")
def say(m):
    s = "[%s] %s" % (time.strftime("%H:%M:%S"), m)
    print(s, flush=True)
    (Z/"logs"/(LINE+"_rs.out.txt")).parent.mkdir(parents=True, exist_ok=True)
    with (Z/"logs"/(LINE+"_rs.out.txt")).open("a", encoding="utf-8") as fh: fh.write(s+"\n")
def t_of(tag, seed, fold):
    q = "%s__%s__%s.npz" % (tag, seed, fold)
    for p in POOLS:
        if (p/q).exists():
            with np.load(p/q) as z: return z["time"]
    return None
with (REPO/"work/v20y_final_20260926/data/train_samples.csv").open(encoding="utf-8-sig", newline="") as fh:
    Y = np.array([[float(r["tap_iron"]), float(r["tap_time_len"])] for r in csv.DictReader(fh)])
hdr = (REPO/"work/v20y_final_20260926/data/train_features.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
X = np.genfromtxt(REPO/"work/v20y_final_20260926/data/train_features.csv", delimiter=",", dtype=float, skip_header=1)[:, 1:]
names = hdr[1:]; idx = {n: i for i, n in enumerate(names)}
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
PRESSURE = ["total_press_diff","upper_press_diff","lower_press_diff"]
BASE_F = ["furnace_throat_temp","hot_air_temp","coal_rate","all_quality","air_press_ratio","coke_rate"]
PAIRS = [("coal_rate","all_quality"),("lower_press_diff","coke_rate"),("upper_press_diff","coke_rate"),
         ("total_press_diff","coal_rate"),("total_press_diff","air_press_ratio"),("coke_rate","air_press_ratio"),
         ("furnace_throat_temp","coke_rate"),("hot_air_temp","coal_rate"),("lower_press_diff","air_press_ratio"),
         ("upper_press_diff","air_press_ratio")]
def basis(v, knots):
    return np.stack([np.ones_like(v), v]+[np.maximum(0.0, v-k) for k in knots], 1)
def fit_spline(Xtr, ytr, Xva, use_pressure, pairs, nk):
    mu, sd = Xtr.mean(0), Xtr.std(0)+1e-9
    cols_tr, cols_va, pen = [], [], []
    for nm in (PRESSURE if use_pressure else BASE_F):
        i = idx[nm]; z = (Xtr[:, i]-mu[i])/sd[i]; knot = np.quantile(z, np.linspace(0.05, 0.95, nk))
        cols_tr.append(basis(z, knot)); cols_va.append(basis((Xva[:, i]-mu[i])/sd[i], knot)); pen += [3.0]*(len(knot)+2)
    for a, b in pairs:
        ia, ib = idx[a], idx[b]
        pa = ((Xtr[:, ia]-mu[ia])/sd[ia])*((Xtr[:, ib]-mu[ib])/sd[ib])
        pb = ((Xva[:, ia]-mu[ia])/sd[ia])*((Xva[:, ib]-mu[ib])/sd[ib])
        knot = np.quantile(pa, np.linspace(0.1, 0.9, max(3, nk-8)))
        cols_tr.append(basis(pa, knot)); cols_va.append(basis(pb, knot)); pen += [1.0]*(len(knot)+2)
    Phi, Psi = np.hstack(cols_tr), np.hstack(cols_va)
    pen = np.array(pen[:Phi.shape[1]]); pen[0] = 0.0
    coef = np.linalg.solve(Phi.T@Phi + np.diag(pen), Phi.T@ytr)
    return Psi@coef
def evaluate(mut):
    key = json.dumps(mut, sort_keys=True)
    h = hashlib.sha256(key.encode()).hexdigest()[:16]
    for ln in LEDGER.read_text(encoding="utf-8").splitlines() if LEDGER.exists() else []:
        if json.loads(ln).get("key") == key: return json.loads(ln)
    dl, sh, ok = [], [], True
    for seed in (1, 2, 3):
        order = SUB[np.random.RandomState(seed).permutation(len(SUB))]
        for k in range(5):
            va = order[k::5]; tr = np.setdiff1d(SUB, va)
            y = Y[:, 1]
            resid = np.log(y[tr]) - np.log(parent[tr])
            pred = fit_spline(X[tr], resid, X[va], mut["pressure"], mut["pairs"], mut["nk"])
            w = mut["w"]
            T = parent[va]*np.exp(w*pred)
            d = np.abs(y[va]-T)-np.abs(y[va]-parent[va])
            (dl if seed < 3 else sh).append(float(d.mean()))
            if abs(float(np.mean(T-parent[va]))) > 0.01: ok = False
    rec = {"key": key, "hash": h, "mut": mut, "sel_mean": float(np.mean(dl)), "sel_neg": int(sum(1 for x in dl if x < 0)),
           "conf_mean": float(np.mean(sh)), "conf_neg": int(sum(1 for x in sh if x < 0)), "level_ok": bool(ok)}
    rec["gate"] = bool(rec["sel_neg"] >= 8 and rec["conf_neg"] == 5 and ok)
    with LEDGER.open("a", encoding="utf-8") as fh: fh.write(json.dumps(rec, ensure_ascii=False)+"\n")
    return rec
def rnd(rng, gen):
    pairs = [PRESSURE and tuple(p) for p in [rng.choice(PAIRS) for _ in range(rng.randint(0, 3))]]
    pairs = [tuple(p) for p in pairs if p]
    return {"pressure": bool(rng.rand() < 0.85), "pairs": pairs, "nk": int(rng.choice([9, 13, 17])), "w": float(rng.choice([0.2, 0.4, 0.6, 0.8, 1.0]))}
say("LINE %s start: Dream-RSI structure search; select on 10 partitions, confirm on 5; gate 8/10 + 5/5 + |level|<0.01s" % LINE.upper())
seed_mut = [{"pressure": True, "pairs": [], "nk": 17, "w": w} for w in (0.4, 0.8)] + \
           [{"pressure": True, "pairs": [("coal_rate","all_quality"),("lower_press_diff","coke_rate"),("upper_press_diff","coke_rate")], "nk": 17, "w": w} for w in (0.4, 0.8)]
best = None
queue = list(seed_mut)
rng = np.random.RandomState(20260930)
for gen in range(6):
    if time.strftime("%H:%M") > "07:30": break
    done = 0
    while queue and done < 14:
        rec = evaluate(queue.pop(0)); done += 1
        if best is None or rec["sel_mean"] < best["sel_mean"]: best = rec
        if rec["gate"]: say("GATE PASSED gen%d hash=%s sel=%+.4f conf=%+.4f mut=%s" % (gen, rec["hash"], rec["sel_mean"], rec["conf_mean"], json.dumps(rec["mut"])[:120]))
    top = sorted([json.loads(l) for l in LEDGER.read_text(encoding="utf-8").splitlines()], key=lambda r: r["sel_mean"])[:3]
    say("gen%d done: best sel=%+.4f conf=%+.4f | top hashes %s" % (gen, best["sel_mean"], best["conf_mean"], [t["hash"] for t in top]))
    for t in top:
        for _ in range(3):
            m = dict(t["mut"]); m["pairs"] = list(m["pairs"])
            if rng.rand() < 0.5 and len(m["pairs"]) < 4:
                p = PAIRS[rng.randint(len(PAIRS))]
                if p not in m["pairs"]: m["pairs"].append(p)
            if rng.rand() < 0.4: m["w"] = float(rng.choice([0.05,0.1,0.15,0.2,0.3]))
            if rng.rand() < 0.3: m["nk"] = int(rng.choice([9,13,17]))
            m["pairs"] = [tuple(p) for p in m["pairs"]]
            queue.append(m)
say("LINE %s done. best=%s" % (LINE.upper(), json.dumps(best, ensure_ascii=False)[:300]))

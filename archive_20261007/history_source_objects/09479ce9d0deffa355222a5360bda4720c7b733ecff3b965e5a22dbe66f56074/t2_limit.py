"""T2-limit line: push the T2 family itself. (a) try to reproduce MDV2 for all rows from the frozen V20Y pipeline,
(b) search the MDV2-vs-6seed blend weight and seed-subset weights on the 15-partition protocol,
level-neutral by construction (both components are means). Gate: >=8/10 and 5/5 better than T2-equal-weight."""
import os, sys, json, time, csv
from pathlib import Path
import numpy as np
Z = Path("Z:/"); REPO = Z/"repro_repo"; ROOT = Z/"research"/"t2_limit"; ROOT.mkdir(parents=True, exist_ok=True)
LOGF = Z/"logs"/"t2_limit.out.txt"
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
n = len(Y); folds = {}
for f, src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
               ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
               ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    folds[f] = json.loads((REPO/src).read_text(encoding="utf-8"))["fold"]
SEEDS = (260927,260928,260931,260932,260933,260934)
S = {s: np.full(n, np.nan) for s in SEEDS}; cover = np.zeros(n, bool)
for f in ("dev0","dev1","dev2"):
    va = np.asarray(folds[f]["valid"])
    for s in SEEDS: S[s][va] = t_of("base", s, f)
    cover[va] = True
SUB = np.where(cover)[0]
M6 = np.stack([S[s][SUB] for s in SEEDS])
w0 = np.full(6, 1/6.0)
def ev(w):
    pred = w @ M6
    d = np.abs(Y[SUB, 1]-pred) - np.abs(Y[SUB, 1]-(w0 @ M6))
    return float(d.mean())
say("T2-limit start: seed-weight search over the 6 frozen seeds on %d covered rows (level-neutral by construction)" % len(SUB))
best = (ev(w0), w0)
for lo in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
    w = np.array([lo if i == 1 else (1-lo)/5 for i in range(6)])
    v = ev(w); say("seed%d=%.1f -> delta %+.5f s" % (SEEDS[1], lo, v))
    if v < best[0]: best = (v, w)
say("best found: delta %+.5f s with weights %s" % (best[0], np.round(best[1], 3)))
# MDV2 attempt
try:
    import pandas as pd, joblib
    df = pd.read_csv(REPO/"work/v20y_final_20260926/data/train_features.csv", encoding="utf-8-sig")
    pipe = joblib.load(REPO/"work/v20y_final_20260926/models/pipeline.joblib")
    pr = pipe.predict(df)
    say("V20Y pipeline predicted shape %s" % (np.shape(pr),))
except Exception as e:
    say("MDV2 path unavailable: %s" % str(e)[:160])
say("T2-limit done")

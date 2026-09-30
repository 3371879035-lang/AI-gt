import os, json, csv, math, time
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k] = "1"
from pathlib import Path
import numpy as np
Z = Path("Z:/"); REPO = Z/"repro_repo"
POOLS = [Z/"research"/"overnight_20260929_new"/"pool", Path("X:/research/overnight_20260929/pool"), Z/"research"/"a4"/"pool", Z/"research"/"a3"/"pool"]
def t_of(tag, seed, fold):
    q = "%s__%s__%s.npz" % (tag, seed, fold)
    for p in POOLS:
        if (p/q).exists():
            with np.load(p/q) as z: return z["time"]
    return None
def load_all():
    with (REPO/"work/v20y_final_20260926/data/train_samples.csv").open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh)); Y = np.array([[float(r["tap_iron"]), float(r["tap_time_len"])] for r in rows])
    hdr = (REPO/"work/v20y_final_20260926/data/train_features.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    X = np.genfromtxt(REPO/"work/v20y_final_20260926/data/train_features.csv", delimiter=",", dtype=float, skip_header=1)[:, 1:]
    folds = {}
    for f, src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
                   ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
                   ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
        folds[f] = json.loads((REPO/src).read_text(encoding="utf-8"))["fold"]
    n = len(Y); parent_t = np.full(n, np.nan, float); cover = np.zeros(n, bool)
    B6 = [("base", s) for s in (260927,260928,260931,260932,260933,260934)]
    for f in ("dev0","dev1","dev2"):
        va = np.asarray(folds[f]["valid"]); P = np.stack([t_of(t, s, f) for t, s in B6])
        parent_t[va] = np.nanmean(P, axis=0); cover[va] = True
    return X, hdr[1:], Y, parent_t, cover, folds, n

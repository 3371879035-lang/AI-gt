"""Take the engine's 35 promoted world members (largest local shape) and apply the OFFICIALLY-VALIDATED
treatment: global-mean neutralisation. Re-evaluate under the three-level protocol; rank by obj = sel + 60*disp."""
import json, sys, glob, time
sys.path.insert(0, r"Z:\driver")
from _common import load_all, t_of
import numpy as np
from pathlib import Path
Z = Path("Z:/"); SRC = Z/"research"/"dream_engine"; LOGF = Z/"logs"/"world_neutral.out.txt"
def say(m):
    s = "[%s] %s" % (time.strftime("%H:%M:%S"), m); print(s, flush=True)
    with LOGF.open("a", encoding="utf-8") as fh: fh.write(s + chr(10))
FL = ("dev0","dev1","dev2")
X, names, Y, parent_t, cover, folds, n = load_all()
y = Y[:, 1]; SUB = np.where(np.isfinite(parent_t))[0]
fo = {f: np.asarray(folds[f]["valid"]) for f in FL}
POS = np.full(n, -1); FC = np.full(n, -1)
for ci, f in enumerate(FL):
    POS[fo[f]] = np.arange(len(fo[f])); FC[fo[f]] = ci
def full_arr(a):
    o = np.zeros(len(SUB))
    for ci, f in enumerate(FL):
        m = FC[SUB] == ci; o[m] = a[f][POS[SUB[m]]]
    return o
P = full_arr({f: np.stack([t_of(t, s, f) for t, s in (("base",260927),("base",260928),("base",260931),("base",260932),("base",260933),("base",260934))]).mean(0) for f in FL})
PARTS = []
for seed in range(1, 7):
    bucket = 1 if seed <= 2 else (2 if seed <= 4 else 3)
    order = SUB[np.random.RandomState(seed).permutation(len(SUB))]
    for i in range(5):
        va_i = order[i::5]; tr_i = np.setdiff1d(SUB, va_i)
        PARTS.append((bucket, np.isin(SUB, va_i), np.isin(SUB, tr_i)))
rows = []
for p in sorted(glob.glob(str(SRC) + "/*.npz")):
    tag = Path(p).stem
    with np.load(p) as z:
        a = {f: z[f] for f in FL if f in z.files}
    if len(a) < 3: continue
    W = full_arr(a)
    Wn = W - (W - P).mean()                 # GLOBAL neutralisation (the validated treatment)
    b = {1: [], 2: [], 3: []}; disp = 0.0
    for bucket, va, tr in PARTS:
        disp = max(disp, abs(float(np.mean(Wn[va]-P[va]))))
        b[bucket].append(float((np.abs(y[SUB][va]-Wn[va]) - np.abs(y[SUB][va]-P[va])).mean()))
    r = {"world": tag, "sel": float(np.mean(b[1])), "conf": float(np.mean(b[2])), "test": float(np.mean(b[3])), "disp": disp}
    r["neg"] = "%d/%d/%d" % (sum(1 for x in b[1] if x<0), sum(1 for x in b[2] if x<0), sum(1 for x in b[3] if x<0))
    r["obj"] = r["sel"] + 60.0*disp
    rows.append(r)
rows.sort(key=lambda r: r["obj"])
say("world members re-evaluated with GLOBAL neutralisation: %d" % len(rows))
for r in rows[:8]:
    say("%-14s sel %+.5f conf %+.5f test %+.5f disp %.4f neg %s obj %+.5f" % (r["world"], r["sel"], r["conf"], r["test"], r["disp"], r["neg"], r["obj"]))
(Z/"research"/"world_neutral.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
say("done")

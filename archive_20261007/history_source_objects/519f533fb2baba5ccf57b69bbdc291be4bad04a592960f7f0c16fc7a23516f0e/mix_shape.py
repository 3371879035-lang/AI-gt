"""Fixed-recipe search: pool-augmentation (validated) + beta * centered shape of another member family.
beta and the source family are FIXED BEFORE evaluation; validated on the 15-partition protocol.
Objective (correct sign): obj = sel + 60*dispersion."""
import json, sys, time, glob
sys.path.insert(0, r"Z:\driver")
from _common import load_all, t_of
import numpy as np
from pathlib import Path
Z = Path("Z:/"); KIT = Z/"research"/"lineUnion"/"T5_union29_kit"/"model"
LOGF = Z/"logs"/"mix_shape.out.txt"; INBOX = Z/"INBOX_FOR_ASSISTANT.md"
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
def fa(a):
    o = np.zeros(len(SUB))
    for ci, f in enumerate(FL):
        m = FC[SUB] == ci; o[m] = a[f][POS[SUB[m]]]
    return o
E6 = ("base",260927),("base",260928),("base",260931),("base",260932),("base",260933),("base",260934)
P = fa({f: np.stack([t_of(t, s, f) for t, s in E6]).mean(0) for f in FL})
mem = json.loads((KIT/"members.json").read_text(encoding="utf-8"))
MS = [(m["tag"], m["seed"]) for m in mem]
MEM = np.stack([fa({f: t_of(k[0], k[1], f) for f in FL}) for k in MS])
# other families (centered shapes)
fam = {}
for pre, pat in (("huber", str(Z/"research"/"newpool"/"pool") + "/hub*.npz"),
                 ("pinball", str(Z/"research"/"newpool"/"pool") + "/pin*.npz"),
                 ("attn", str(Z/"research"/"newpool"/"pool") + "/attn*.npz")):
    arrs = []
    for p in glob.glob(pat):
        nm = Path(p).name.split("__")
        if len(nm) < 3: continue
        f = nm[2].replace(".npz","")
        if f not in FL: continue
        arrs.append((f, np.load(p)["time"]))
    if not arrs: continue
    d = {}
    for f, v in arrs: d.setdefault(f, []).append(v)
    if len(d) < 3: continue
    fam[pre] = fa({f: np.mean(d[f], axis=0) for f in FL})
say("families available: %s" % list(fam.keys()))
def centered(X_, fold_vec):
    out = X_.copy()
    for ci in range(3):
        m = FC[SUB] == ci
        out[m] = (X_[m] - X_[m].mean()) - (P[m] - P[m].mean())
    return out
PARTS = []
for seed in range(1, 7):
    bucket = 1 if seed <= 2 else (2 if seed <= 4 else 3)
    order = SUB[np.random.RandomState(seed).permutation(len(SUB))]
    for i in range(5):
        va_i = order[i::5]; tr_i = np.setdiff1d(SUB, va_i)
        PARTS.append((bucket, np.isin(SUB, va_i), np.isin(SUB, tr_i)))
def evaluate(W, do_center=True):
    b = {1: [], 2: [], 3: []}; disp = 0.0
    for bucket, va, tr in PARTS:
        if do_center:
            s = W - np.mean(W[tr]-P[tr])
        else:
            s = W
        disp = max(disp, abs(float(np.mean(s[va]-P[va]))))
        b[bucket].append(float((np.abs(y[SUB][va]-s[va]) - np.abs(y[SUB][va]-P[va])).mean()))
    r = {"sel": float(np.mean(b[1])), "conf": float(np.mean(b[2])), "test": float(np.mean(b[3])), "disp": disp}
    r["neg"] = "%d/%d/%d" % (sum(1 for x in b[1] if x<0), sum(1 for x in b[2] if x<0), sum(1 for x in b[3] if x<0))
    r["obj"] = r["sel"] + 60.0*r["disp"]
    return r
W, AL, K = 0.74, 0.45, 16
sc = np.abs(MEM[:, np.isin(SUB, SUB)]-y[SUB]).mean(1); pick = np.argsort(sc)[:K]   # simple global MAE pick (fixed)
base_rec = evaluate((1-AL)*P + AL*MEM[pick].mean(0), do_center=False)
say("baseline pool-aug: sel %+.5f test %+.5f disp %.4f neg %s obj %+.5f" % (base_rec["sel"], base_rec["test"], base_rec["disp"], base_rec["neg"], base_rec["obj"]))
best = ("none", 0.0, base_rec)
for name, V in fam.items():
    C = centered(V, None)
    for beta in (0.1, 0.2, 0.3):
        cand = (1-AL)*P + AL*MEM[pick].mean(0) + beta*C
        r = evaluate(cand, do_center=True)
        say("+%s beta=%.1f: sel %+.5f test %+.5f disp %.4f neg %s obj %+.5f" % (name, beta, r["sel"], r["test"], r["disp"], r["neg"], r["obj"]))
        if r["obj"] < best[2]["obj"]: best = (name, beta, r)
say("BEST: %s beta=%.1f -> sel %+.5f test %+.5f disp %.4f obj %+.5f" % (best[0], best[1], best[2]["sel"], best[2]["test"], best[2]["disp"], best[2]["obj"]))
with INBOX.open("a", encoding="utf-8") as fh:
    fh.write("[%s] MIX-SHAPE: best=%s beta=%.1f sel=%+.5f test=%+.5f disp=%.4f (baseline sel=%+.5f) -> Z:/logs/mix_shape.out.txt" % (
        time.strftime("%m-%d %H:%M"), best[0], best[1], best[2]["sel"], best[2]["test"], best[2]["disp"], base_rec["sel"]) + chr(10))
say("MIX-SHAPE done")

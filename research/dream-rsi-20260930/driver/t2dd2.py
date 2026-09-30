"""T2 deep-dive, VECTORISED (fast): MDV2 reconstruction variants x weight w x level-neutral pool augmentation.
Variants: (A) mdv2 = 2*ref - mean(champions) [a4.py's]; (B) mdv2 = ref (reference alone); (C) mdv2 = 0.5*ref + 0.5*mean(champions).
Protocol: sel seeds1-2 / conf seeds3-4 / TEST seeds5-6, five folds each. Gate >=8/10 each; magnitude bar -0.05 s."""
import sys, json, time
sys.path.insert(0, r"Z:\driver")
from _common import *
import numpy as np
Z = Path("Z:/"); ROOT = Z/"research"/"t2_deep_dive"; ROOT.mkdir(parents=True, exist_ok=True); LOGF = Z/"logs"/"t2dd2.out.txt"
def say(m):
    s = "[%s] %s" % (time.strftime("%H:%M:%S"), m); print(s, flush=True)
    with LOGF.open("a", encoding="utf-8") as fh: fh.write(s+"\n")
X, names, Y, parent_t, cover, folds, n = load_all()
y = Y[:, 1]
FL = ("dev0","dev1","dev2")
def ref_and_ch(fold):
    rp = REPO/f"work/agent_dream_20260927_v4/evidence/r19b/{fold}/champion_development_reference.npz"
    if not rp.exists() and fold == "dev2":
        rp = REPO/"work/structural_dream_20260927_r11_logsmooth/runs/dev2/champion_development_reference.npz"
    if rp.exists():
        with np.load(rp) as z: ref = z["pred"][:, 1].copy()
    else:
        with np.load(REPO/f"work/agent_dream_20260927_v4/evidence/r19b/{fold}/MATCHED.npz") as z: ref = z["baseline"][:, 1].copy()
    arr = []
    for s in (260927, 260928):
        p = REPO/f"work/agent_dream_20260927_v4/evidence/r19b/{fold}/jobs/champion_expert_{s}/prediction.npz"
        if not p.exists() and fold == "dev2":
            p = REPO/f"work/structural_dream_20260927_r11_logsmooth/runs/dev2/jobs/champion_expert_{s}/prediction.npz"
        with np.load(p) as z: arr.append(z["raw"][:, 1] if "raw" in z.files else z["pred"][:, 1])
    return ref, np.mean(arr, axis=0)
REF, CH = {}, {}
for f in FL: REF[f], CH[f] = ref_and_ch(f)
B6 = [("base", s) for s in (260927,260928,260931,260932,260933,260934)]
M6 = {f: np.stack([t_of(t, s, f) for t, s in B6]).mean(0) for f in FL}
mem = json.loads((Z/"research"/"lineUnion"/"T5_union29_kit"/"model"/"members.json").read_text(encoding="utf-8"))
MS = [(m["tag"], m["seed"]) for m in mem]
# full-length arrays on SUB rows
SUB = np.where(np.isfinite(parent_t))[0]
fold_code = np.full(n, -1); pos = np.full(n, -1)
for ci, f in enumerate(FL):
    fi = np.asarray(folds[f]["valid"]); fold_code[fi] = ci; pos[fi] = np.arange(len(fi))
assert (fold_code[SUB] >= 0).all()
Ysub = y[SUB]
def full(arrs):
    out = np.zeros(len(SUB))
    for ci, f in enumerate(FL):
        m = fold_code[SUB] == ci
        out[m] = arrs[f][pos[SUB][m]]
    return out
M6S = full(M6)
REFS = full(REF); CHS = full(CH)
MEM = np.zeros((len(MS), len(SUB)))
for j, k in enumerate(MS):
    arrs = {f: t_of(k[0], k[1], f) for f in FL}
    ok = all(v is not None for v in arrs.values())
    MEM[j] = full(arrs) if ok else np.nan
MEMA = np.isfinite(MEM).all(0)
say("vectorised deep-dive: SUB=%d members=%d" % (len(SUB), len(MS)))
def ev(mdvmode, w, a, k):
    if mdvmode == "A": mdv = 2*REFS - CHS
    elif mdvmode == "B": mdv = REFS
    else: mdv = 0.5*REFS + 0.5*CHS
    P = w*mdv + (1-w)*M6S
    b = {1: [], 2: [], 3: []}
    for seed in range(1, 7):
        bucket = 1 if seed <= 2 else (2 if seed <= 4 else 3)
        order = SUB[np.random.RandomState(seed).permutation(len(SUB))]
        for i in range(5):
            va_i = order[i::5]; tr_i = np.setdiff1d(SUB, va_i)
            va = np.isin(SUB, va_i); tr = np.isin(SUB, tr_i)
            if k > 0:
                sc = np.abs(MEM[:, tr] - Ysub[tr]).mean(1); pick = np.argsort(sc)[:k]
                C = MEM[pick].mean(0)
                pred = (1-a)*P + a*C
            else:
                pred = P
            lvl = float(np.mean(pred[tr] - P[tr]))
            d = np.abs(Ysub[va] - (pred[va] - lvl)) - np.abs(Ysub[va] - P[va])
            b[bucket].append(float(d.mean()))
    r = {"arm": "mdv%s_w%.1f_a%.1f_k%d" % (mdvmode, w, a, k), "sel_neg": int(sum(1 for x in b[1] if x<0)), "sel_mean": float(np.mean(b[1])),
         "conf_neg": int(sum(1 for x in b[2] if x<0)), "conf_mean": float(np.mean(b[2])),
         "test_neg": int(sum(1 for x in b[3] if x<0)), "test_mean": float(np.mean(b[3]))}
    r["gate"] = bool(r["sel_neg"]>=8 and r["conf_neg"]>=8 and r["test_neg"]>=8)
    r["meets_S4"] = bool(r["gate"] and r["sel_mean"]<=-0.05 and r["conf_mean"]<=-0.05 and r["test_mean"]<=-0.05)
    return r
res = [ev(m, w, a, k) for m in ("A","B","C") for w in (0.3,0.4,0.5,0.6,0.7) for a in (0.0,0.3,0.5) for k in (0,8,16)]
res.sort(key=lambda r: r["sel_mean"])
for r in res[:8]:
    say("%-20s sel %d/10 (%+.5f) conf %d/10 (%+.5f) TEST %d/10 (%+.5f) gate=%s S4=%s" % (r["arm"], r["sel_neg"], r["sel_mean"], r["conf_neg"], r["conf_mean"], r["test_neg"], r["test_mean"], r["gate"], r["meets_S4"]))
say("DONE: %d configs, gate=%d, S4=%d" % (len(res), sum(1 for r in res if r["gate"]), sum(1 for r in res if r["meets_S4"])))
with (ROOT/"t2dd2_ledger.jsonl").open("a", encoding="utf-8") as fh:
    for r in res: fh.write(json.dumps(r)+"\n")

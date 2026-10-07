"""Subset optimisation inside the only officially-positive family: greedy member swaps that minimise the level
dispersion while keeping the shape gain. Objective: shape - 60*level (receipt-informed)."""
import sys, json, time
sys.path.insert(0, r"Z:\driver")
from _common import load_all, t_of
import numpy as np
from pathlib import Path
Z = Path("Z:/"); LOGF = Z/"logs"/"subset_opt.out.txt"; INBOX = Z/"INBOX_FOR_ASSISTANT.md"
def say(m):
    s = "[%s] %s" % (time.strftime("%H:%M:%S"), m); print(s, flush=True)
    with LOGF.open("a", encoding="utf-8") as fh: fh.write(s + chr(10))
FL = ("dev0","dev1","dev2")
X, names, Y, parent_t, cover, folds, n = load_all()
y = Y[:, 1]; SUB = np.where(np.isfinite(parent_t))[0]
mem = json.loads((Z/"research"/"lineUnion"/"T5_union29_kit"/"model"/"members.json").read_text(encoding="utf-8"))
MS = [(m["tag"], m["seed"]) for m in mem]
fc = np.full(n, -1); po = np.full(n, -1)
for ci, f in enumerate(FL):
    fi = np.asarray(folds[f]["valid"]); fc[fi] = ci; po[fi] = np.arange(len(fi))
def full(a):
    o = np.zeros(len(SUB))
    for ci, f in enumerate(FL):
        m = fc[SUB] == ci; o[m] = a[f][po[SUB][m]]
    return o
M6 = full({f: np.stack([t_of(t, s, f) for t, s in (("base",260927),("base",260928),("base",260931),("base",260932),("base",260933),("base",260934))]).mean(0) for f in FL})
MEM = np.stack([full({f: t_of(k[0], k[1], f) for f in FL}) for k in MS])
def ref_and_ch(fold):
    rp = Z/"repro_repo"/("work/agent_dream_20260927_v4/evidence/r19b/%s/champion_development_reference.npz" % fold)
    if not rp.exists() and fold == "dev2": rp = Z/"repro_repo"/"work/structural_dream_20260927_r11_logsmooth/runs/dev2/champion_development_reference.npz"
    if rp.exists():
        with np.load(rp) as z: ref = z["pred"][:, 1].copy()
    else:
        with np.load(Z/"repro_repo"/("work/agent_dream_20260927_v4/evidence/r19b/%s/MATCHED.npz" % fold)) as z: ref = z["baseline"][:, 1].copy()
    arr = []
    for s in (260927, 260928):
        p = Z/"repro_repo"/("work/agent_dream_20260927_v4/evidence/r19b/%s/jobs/champion_expert_%d/prediction.npz" % (fold, s))
        if not p.exists() and fold == "dev2": p = Z/"repro_repo"/("work/structural_dream_20260927_r11_logsmooth/runs/dev2/jobs/champion_expert_%d/prediction.npz" % s)
        with np.load(p) as z: arr.append(z["raw"][:, 1] if "raw" in z.files else z["pred"][:, 1])
    return 2.0*ref - np.mean(arr, axis=0)
MDV = full({f: ref_and_ch(f) for f in FL})
W, AL = 0.74, 0.45
P = W*MDV + (1-W)*M6
PARTS = []
for seed in range(1, 7):
    bucket = 1 if seed <= 2 else (2 if seed <= 4 else 3)
    order = SUB[np.random.RandomState(seed).permutation(len(SUB))]
    for i in range(5):
        va_i = order[i::5]; tr_i = np.setdiff1d(SUB, va_i)
        PARTS.append((bucket, np.isin(SUB, va_i), np.isin(SUB, tr_i)))
def evaluate(idx):
    b = {1: [], 2: [], 3: []}; lv = 0.0
    for bucket, va, tr in PARTS:
        pred = (1-AL)*P + AL*MEM[list(idx)].mean(0)
        pred = pred - float(np.mean(pred[tr]-P[tr]))
        lv = max(lv, abs(float(np.mean(pred[va]-P[va]))))
        b[bucket].append(float((np.abs(y[SUB][va]-pred[va]) - np.abs(y[SUB][va]-P[va])).mean()))
    r = {"level": lv, "sel": float(np.mean(b[1])), "conf": float(np.mean(b[2])), "test": float(np.mean(b[3]))}
    r["score"] = r["sel"] - 60.0*lv
    r["neg"] = "%d/%d/%d" % (sum(1 for x in b[1] if x < 0), sum(1 for x in b[2] if x < 0), sum(1 for x in b[3] if x < 0))
    return r
if __name__ == "__main__":
    # start from the top-16 by robust MAE
    rr = np.full(n, np.nan)
    for f in FL:
        va = np.asarray(folds[f]["valid"])
        rr[va] = np.abs(np.stack([t_of(k[0], k[1], f) for k in MS]).mean(0) - y[va])
    parts = np.array_split(SUB, 3)
    worst = np.array([np.nanmax([np.nanmean(rr[p]) for p in parts]) for _ in MS])
    cur = list(np.argsort(worst)[:16])
    best = evaluate(cur); say("start: level %.4f sel %+.5f score %+.5f (%s)" % (best["level"], best["sel"], best["score"], best["neg"]))
    for rnd in range(3):
        improved = False
        for i in range(len(cur)):
            for cand in range(len(MS)):
                if cand in cur: continue
                trial = list(cur); trial[i] = cand
                r = evaluate(trial)
                if r["score"] < best["score"] - 1e-5:
                    cur, best = trial, r; improved = True
                    say("round%d swap -> %s: level %.4f sel %+.5f score %+.5f (%s)" % (rnd, [MS[j] for j in cur], r["level"], r["sel"], r["score"], r["neg"]))
        if not improved: break
    say("FINAL subset: " + json.dumps([MS[j] for j in cur]))
    say("FINAL metrics: level %.4f sel %+.5f conf %+.5f test %+.5f neg %s" % (best["level"], best["sel"], best["conf"], best["test"], best["neg"]))
    (Z/"research"/"subset_best.json").write_text(json.dumps({"idx": cur, "members": [MS[j] for j in cur], "metrics": best}, ensure_ascii=False, indent=1), encoding="utf-8")
    with INBOX.open("a", encoding="utf-8") as fh:
        fh.write("[%s] SUBSET OPT: level %.4f sel %+.5f test %+.5f neg %s (w=%.2f a=%.2f) -> Z:/research/subset_best.json" % (
            time.strftime("%H:%M"), best["level"], best["sel"], best["test"], best["neg"], W, AL) + chr(10))
    say("SUBSET OPT done")

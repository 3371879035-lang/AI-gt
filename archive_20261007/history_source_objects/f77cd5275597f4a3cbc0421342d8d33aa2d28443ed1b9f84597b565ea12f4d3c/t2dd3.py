"""T2 deep-dive, stage 2: finer w, larger k, robust selection, and RECORDED level (audit flag).
Level predicate: |mean(pred - parent)| on the held-out rows must be < 0.01 s."""
import sys, json, time
sys.path.insert(0, r"Z:\driver")
from _common import *
import numpy as np
Z = Path("Z:/"); LOGF = Z/"logs"/"t2dd3.out.txt"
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
REF = {}; CH = {}
for f in FL: REF[f], CH[f] = ref_and_ch(f)
B6 = [("base", s) for s in (260927,260928,260931,260932,260933,260934)]
M6 = {f: np.stack([t_of(t, s, f) for t, s in B6]).mean(0) for f in FL}
mem = json.loads((Z/"research"/"lineUnion"/"T5_union29_kit"/"model"/"members.json").read_text(encoding="utf-8"))
MS = [(m["tag"], m["seed"]) for m in mem]
SUB = np.where(np.isfinite(parent_t))[0]
fc = np.full(n, -1); po = np.full(n, -1)
for ci, f in enumerate(FL):
    fi = np.asarray(folds[f]["valid"]); fc[fi] = ci; po[fi] = np.arange(len(fi))
def full(arrs):
    out = np.zeros(len(SUB))
    for ci, f in enumerate(FL):
        m = fc[SUB] == ci; out[m] = arrs[f][po[SUB][m]]
    return out
Ysub = y[SUB]; M6S = full(M6); REFS = full(REF); CHS = full(CH); MDV = 2*REFS - CHS
MEM = np.zeros((len(MS), len(SUB)))
for j, k in enumerate(MS):
    MEM[j] = full({f: t_of(k[0], k[1], f) for f in FL})
say("stage2 start: SUB=%d members=%d (level recorded)" % (len(SUB), len(MS)))
res = []
for w in (0.65, 0.70, 0.75, 0.80):
    P = w*MDV + (1-w)*M6S
    for a in (0.4, 0.5, 0.6):
        for k in (16, 20, 23):
            for crit in ("mae", "robust"):
                b = {1: [], 2: [], 3: []}; lv = 0.0
                for seed in range(1, 7):
                    bucket = 1 if seed <= 2 else (2 if seed <= 4 else 3)
                    order = SUB[np.random.RandomState(seed).permutation(len(SUB))]
                    for i in range(5):
                        va_i = order[i::5]; tr_i = np.setdiff1d(SUB, va_i)
                        va = np.isin(SUB, va_i); tr = np.isin(SUB, tr_i)
                        if crit == "mae":
                            sc = np.abs(MEM[:, tr]-Ysub[tr]).mean(1)
                        else:
                            parts = np.array_split(np.arange(tr.sum()), 3)
                            sc = np.stack([np.abs(MEM[:, tr][:, p]-Ysub[tr][p]).mean(1) for p in parts]).max(0)
                        pick = np.argsort(sc)[:k]
                        C = MEM[pick].mean(0)
                        pred = (1-a)*P + a*C
                        lvl_tr = float(np.mean(pred[tr]-P[tr]))
                        pred = pred - lvl_tr
                        lv = max(lv, abs(float(np.mean(pred[va]-P[va]))))
                        d = np.abs(Ysub[va]-pred[va]) - np.abs(Ysub[va]-P[va])
                        b[bucket].append(float(d.mean()))
                r = {"arm": "w%.2f_a%.1f_k%d_%s" % (w, a, k, crit), "w": w, "alpha": a, "k": k, "crit": crit, "level": lv,
                     "sel_neg": int(sum(1 for x in b[1] if x<0)), "sel_mean": float(np.mean(b[1])),
                     "conf_neg": int(sum(1 for x in b[2] if x<0)), "conf_mean": float(np.mean(b[2])),
                     "test_neg": int(sum(1 for x in b[3] if x<0)), "test_mean": float(np.mean(b[3]))}
                r["gate"] = bool(r["sel_neg"]>=8 and r["conf_neg"]>=8 and r["test_neg"]>=8 and lv < 0.01)
                r["meets_S4"] = bool(r["gate"] and r["sel_mean"]<=-0.05 and r["conf_mean"]<=-0.05 and r["test_mean"]<=-0.05)
                res.append(r)
res.sort(key=lambda r: r["sel_mean"])
for r in res[:8]:
    say("%-22s sel %d/10 (%+.5f) conf %d/10 (%+.5f) TEST %d/10 (%+.5f) level=%.4f gate=%s S4=%s" % (r["arm"], r["sel_neg"], r["sel_mean"], r["conf_neg"], r["conf_mean"], r["test_neg"], r["test_mean"], r["level"], r["gate"], r["meets_S4"]))
say("stage2 done: %d configs, gate=%d, S4=%d, min sel=%+.5f" % (len(res), sum(1 for r in res if r["gate"]), sum(1 for r in res if r["meets_S4"]), res[0]["sel_mean"]))
with (Z/"research"/"t2_deep_dive"/"t2dd3_ledger.jsonl").open("a", encoding="utf-8") as fh:
    for r in res: fh.write(json.dumps(r)+"\n")

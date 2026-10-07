"""Screen the pool-augmentation family with the criterion the receipts actually support:
per-partition level spread <= 0.05 s (W07b succeeded at 0.052; narrow failed at 0.081), maximise |shape|."""
import sys, json
sys.path.insert(0, r"Z:\driver")
from _common import load_all, t_of
import numpy as np
from pathlib import Path
Z = Path("Z:/")
X, names, Y, parent_t, cover, folds, n = load_all()
y = Y[:, 1]; FL = ("dev0","dev1","dev2")
B6 = [("base", s) for s in (260927,260928,260931,260932,260933,260934)]
P = {f: np.stack([t_of(t, s, f) for t, s in B6]).mean(0) for f in FL}
mem = json.loads((Z/"research"/"lineUnion"/"T5_union29_kit"/"model"/"members.json").read_text(encoding="utf-8"))
MS = [(m["tag"], m["seed"]) for m in mem]
SUB = np.where(np.isfinite(parent_t))[0]
fc = np.full(n, -1); po = np.full(n, -1)
for ci, f in enumerate(FL):
    fi = np.asarray(folds[f]["valid"]); fc[fi] = ci; po[fi] = np.arange(len(fi))
def full(arrs):
    o = np.zeros(len(SUB))
    for ci, f in enumerate(FL):
        m = fc[SUB] == ci; o[m] = arrs[f][po[SUB][m]]
    return o
M6 = full(P)
MEM = np.stack([full({f: t_of(k[0], k[1], f) for f in FL}) for k in MS])
def ref_and_ch(fold):
    rp = Z/"repro_repo"/f"work/agent_dream_20260927_v4/evidence/r19b/{fold}/champion_development_reference.npz"
    if not rp.exists() and fold == "dev2": rp = Z/"repro_repo"/"work/structural_dream_20260927_r11_logsmooth/runs/dev2/champion_development_reference.npz"
    if rp.exists():
        with np.load(rp) as z: ref = z["pred"][:, 1].copy()
    else:
        with np.load(Z/"repro_repo"/f"work/agent_dream_20260927_v4/evidence/r19b/{fold}/MATCHED.npz") as z: ref = z["baseline"][:, 1].copy()
    arr = []
    for s in (260927, 260928):
        p = Z/"repro_repo"/f"work/agent_dream_20260927_v4/evidence/r19b/{fold}/jobs/champion_expert_{s}/prediction.npz"
        if not p.exists() and fold == "dev2": p = Z/"repro_repo"/f"work/structural_dream_20260927_r11_logsmooth/runs/dev2/jobs/champion_expert_{s}/prediction.npz"
        with np.load(p) as z: arr.append(z["raw"][:, 1] if "raw" in z.files else z["pred"][:, 1])
    return 2.0*ref - np.mean(arr, axis=0)
MDV = full({f: ref_and_ch(f) for f in FL})
Ysub = y[SUB]
out = []
for w in (0.55, 0.60, 0.65, 0.70):
    Pw = w*MDV + (1-w)*M6
    for a in (0.3, 0.4, 0.5):
        for k in (8, 12, 16, 20):
            b = {1: [], 2: [], 3: []}; lv = 0.0
            for seed in range(1, 7):
                bucket = 1 if seed <= 2 else (2 if seed <= 4 else 3)
                order = SUB[np.random.RandomState(seed).permutation(len(SUB))]
                for i in range(5):
                    va_i = order[i::5]; tr_i = np.setdiff1d(SUB, va_i)
                    va = np.isin(SUB, va_i); tr = np.isin(SUB, tr_i)
                    parts = np.array_split(np.arange(tr.sum()), 3)
                    sc = np.stack([np.abs(MEM[:, tr][:, p]-Ysub[tr][p]).mean(1) for p in parts]).max(0)
                    pick = np.argsort(sc)[:k]
                    C = MEM[pick].mean(0)
                    pred = (1-a)*Pw + a*C
                    pred = pred - float(np.mean(pred[tr]-Pw[tr]))
                    lv = max(lv, abs(float(np.mean(pred[va]-Pw[va]))))
                    d = np.abs(Ysub[va]-pred[va]) - np.abs(Ysub[va]-Pw[va])
                    b[bucket].append(float(d.mean()))
            r = {"arm": "w%.2f_a%.1f_k%d" % (w, a, k), "level": lv,
                 "sel": float(np.mean(b[1])), "sel_neg": int(sum(1 for x in b[1] if x < 0)),
                 "conf": float(np.mean(b[2])), "conf_neg": int(sum(1 for x in b[2] if x < 0)),
                 "test": float(np.mean(b[3])), "test_neg": int(sum(1 for x in b[3] if x < 0))}
            out.append(r)
out.sort(key=lambda r: r["sel"])
print("%-16s %8s %9s %9s %9s  neg(s/c/t)" % ("arm","level","sel","conf","test"))
for r in out[:10]:
    print("%-16s %8.4f %+9.5f %+9.5f %+9.5f  %s/%s/%s" % (r["arm"], r["level"], r["sel"], r["conf"], r["test"], r["sel_neg"], r["conf_neg"], r["test_neg"]))
safe = [r for r in out if r["level"] <= 0.05]
print("\ncandidates with level <= 0.05: %d" % len(safe))
for r in safe[:5]:
    print("  %-16s level %.4f sel %+.5f conf %+.5f test %+.5f" % (r["arm"], r["level"], r["sel"], r["conf"], r["test"]))
(Z/"research"/"safe_sweep.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

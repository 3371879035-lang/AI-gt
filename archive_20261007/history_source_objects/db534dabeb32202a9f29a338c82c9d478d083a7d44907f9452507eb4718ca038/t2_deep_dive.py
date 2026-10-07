"""T2 DEEP-DIVE (finally done properly): reconstruct the per-fold MDV2 (a4.py's formula) so the T2 composition
itself can be scored on folds, then sweep (w = MDV2 weight) x (level-neutral pool augmentation alpha,k).
Protocol: sel seeds1-2 / conf seeds3-4 / TEST seeds5-6, five folds each. Gate: >=8/10 each; magnitude bar -0.05 s."""
import sys, json, time
sys.path.insert(0, r"Z:\driver")
from _common import *
import numpy as np
Z = Path("Z:/"); ROOT = Z/"research"/"t2_deep_dive"; ROOT.mkdir(parents=True, exist_ok=True); LOGF = Z/"logs"/"t2_deep_dive.out.txt"
def say(m):
    s = "[%s] %s" % (time.strftime("%H:%M:%S"), m); print(s, flush=True)
    with LOGF.open("a", encoding="utf-8") as fh: fh.write(s+"\n")
X, names, Y, parent_t, cover, folds, n = load_all()
y = Y[:, 1]; SUB = np.where(np.isfinite(parent_t))[0]
SEEDS_OLD = [260927, 260928]
def mdv2_dev(fold):
    ref_path = REPO/f"work/agent_dream_20260927_v4/evidence/r19b/{fold}/champion_development_reference.npz"
    if not ref_path.exists() and fold == "dev2":
        ref_path = REPO/"work/structural_dream_20260927_r11_logsmooth/runs/dev2/champion_development_reference.npz"
    if ref_path.exists():
        with np.load(ref_path) as z: ref = z["pred"][:, 1].copy()
    else:
        with np.load(REPO/f"work/agent_dream_20260927_v4/evidence/r19b/{fold}/MATCHED.npz") as z: ref = z["baseline"][:, 1].copy()
    arr = []
    for s in SEEDS_OLD:
        p = REPO/f"work/agent_dream_20260927_v4/evidence/r19b/{fold}/jobs/champion_expert_{s}/prediction.npz"
        if not p.exists() and fold == "dev2":
            p = REPO/f"work/structural_dream_20260927_r11_logsmooth/runs/dev2/jobs/champion_expert_{s}/prediction.npz"
        with np.load(p) as z: arr.append(z["raw"][:, 1] if "raw" in z.files else z["pred"][:, 1])
    return 2.0*ref - np.mean(arr, axis=0)
MDV = {f: mdv2_dev(f) for f in ("dev0","dev1","dev2")}
B6 = [("base", s) for s in (260927,260928,260931,260932,260933,260934)]
M6 = {f: np.stack([t_of(t, s, f) for t, s in B6]).mean(0) for f in ("dev0","dev1","dev2")}
mem = json.loads((Z/"research"/"lineUnion"/"T5_union29_kit"/"model"/"members.json").read_text(encoding="utf-8"))
MS = [(m["tag"], m["seed"]) for m in mem]
say("T2 deep-dive start: MDV2 reconstructed per fold; sweep w x (alpha,k) with level-neutral pool augmentation")
res = []
for w in (0.3, 0.4, 0.5, 0.6, 0.7):
    base_parent = {f: w*MDV[f] + (1-w)*M6[f] for f in ("dev0","dev1","dev2")}
    for a in (0.0, 0.3, 0.5):
        for k in (0, 8, 16):
            b = {1: [], 2: [], 3: []}
            for seed in range(1, 7):
                bucket = 1 if seed <= 2 else (2 if seed <= 4 else 3)
                order = SUB[np.random.RandomState(seed).permutation(len(SUB))]
                for i in range(5):
                    va = order[i::5]; tr = np.setdiff1d(SUB, va)
                    def gather(rows, pick=None):
                        idxs = []
                        for f in ("dev0","dev1","dev2"):
                            fi = np.asarray(folds[f]["valid"])
                            m = np.isin(fi, rows)
                            if m.any(): idxs.append((fi[m], f, m))
                        return idxs
                    if k > 0:
                        sc = np.full(len(MS), np.inf)
                        for j, key in enumerate(MS):
                            vals, ok = [], True
                            for f in ("dev0","dev1","dev2"):
                                fi = np.asarray(folds[f]["valid"]); m = np.isin(fi, tr)
                                if m.any():
                                    arr = t_of(key[0], key[1], f)
                                    if arr is None: ok = False; break
                                    vals.append(arr[m])
                            if ok and vals:
                                v = np.concatenate(vals)
                                if len(v) == len(tr): sc[j] = np.abs(v-y[tr]).mean()
                        pick = np.argsort(sc)[:k]
                    else:
                        pick = []
                    rows_all = np.sort(va); P = np.zeros(len(rows_all)); C = np.zeros(len(rows_all))
                    for t, r in enumerate(rows_all):
                        for f in ("dev0","dev1","dev2"):
                            fi = np.asarray(folds[f]["valid"]); m = np.where(fi == r)[0]
                            if len(m):
                                P[t] = base_parent[f][m[0]]
                                if k > 0:
                                    vs = [t_of(MS[j][0], MS[j][1], f)[m[0]] for j in pick if t_of(MS[j][0], MS[j][1], f) is not None]
                                    C[t] = np.mean(vs) if vs else P[t]
                                else:
                                    C[t] = P[t]
                                break
                    pred = P if k == 0 else (1-a)*P + a*C
                    lvl = float(np.mean(pred - P))
                    d = np.abs(y[rows_all]-(pred-lvl)) - np.abs(y[rows_all]-P)
                    b[bucket].append(float(d.mean()))
            r = {"arm": "w%.1f_a%.1f_k%d" % (w, a, k), "w": w, "alpha": a, "k": k,
                 "sel_neg": int(sum(1 for x in b[1] if x<0)), "sel_mean": float(np.mean(b[1])),
                 "conf_neg": int(sum(1 for x in b[2] if x<0)), "conf_mean": float(np.mean(b[2])),
                 "test_neg": int(sum(1 for x in b[3] if x<0)), "test_mean": float(np.mean(b[3]))}
            r["gate"] = bool(r["sel_neg"]>=8 and r["conf_neg"]>=8 and r["test_neg"]>=8)
            r["meets_S4"] = bool(r["gate"] and r["sel_mean"] <= -0.05 and r["conf_mean"] <= -0.05 and r["test_mean"] <= -0.05)
            res.append(r)
            if r["sel_neg"] >= 7 or r["meets_S4"]:
                say("%-16s sel %d/10 (%+.5f) conf %d/10 (%+.5f) TEST %d/10 (%+.5f) gate=%s S4=%s" % (r["arm"], r["sel_neg"], r["sel_mean"], r["conf_neg"], r["conf_mean"], r["test_neg"], r["test_mean"], r["gate"], r["meets_S4"]))
res.sort(key=lambda r: r["sel_mean"])
say("BEST 5:")
for r in res[:5]:
    say("  %-16s sel %d/10 (%+.5f) conf %d/10 (%+.5f) TEST %d/10 (%+.5f) gate=%s" % (r["arm"], r["sel_neg"], r["sel_mean"], r["conf_neg"], r["conf_mean"], r["test_neg"], r["test_mean"], r["gate"]))
say("T2 deep-dive done: %d configs, %d gate passes, %d meet S4" % (len(res), sum(1 for r in res if r["gate"]), sum(1 for r in res if r["meets_S4"])))
with (ROOT/"t2_deep_dive_ledger.jsonl").open("a", encoding="utf-8") as fh:
    for r in res: fh.write(json.dumps(r)+"\n")

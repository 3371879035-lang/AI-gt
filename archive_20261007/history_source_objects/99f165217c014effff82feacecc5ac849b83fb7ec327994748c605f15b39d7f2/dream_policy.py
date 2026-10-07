"""Dream-RSI + RRSI, implemented as a POLICY over the T2-augmentation family (history -> proposals).
Dream-RSI: fit a response surface on the ledger (w, alpha, k, crit) -> predicted fold-space magnitude AND level
residual; sample the next batch by predicted penalised gain (jitter = exploration), not by a fixed grid.
RRSI: hash dedupe, stall detection (3 batches without frontier improvement -> ban the family), cost budget,
pre-registered hypothesis per batch. Gate: sel>=8/10, conf>=8/10, test>=8/10, |level|<0.01 s."""
import sys, json, time, hashlib, itertools
sys.path.insert(0, r"Z:\driver")
from _common import *
import numpy as np
Z = Path("Z:/"); ROOT = Z/"research"/"dream_policy"; ROOT.mkdir(parents=True, exist_ok=True)
LEDGER = ROOT/"policy_ledger.jsonl"; LOGF = Z/"logs"/"dream_policy.out.txt"
def say(m):
    s = "[%s] %s" % (time.strftime("%H:%M:%S"), m); print(s, flush=True)
    with LOGF.open("a", encoding="utf-8") as fh: fh.write(s+"\n")
X, names, Y, parent_t, cover, folds, n = load_all()
y = Y[:, 1]; FL = ("dev0","dev1","dev2")
def ref_and_ch(fold):
    rp = REPO/f"work/agent_dream_20260927_v4/evidence/r19b/{fold}/champion_development_reference.npz"
    if not rp.exists() and fold == "dev2": rp = REPO/"work/structural_dream_20260927_r11_logsmooth/runs/dev2/champion_development_reference.npz"
    if rp.exists():
        with np.load(rp) as z: ref = z["pred"][:, 1].copy()
    else:
        with np.load(REPO/f"work/agent_dream_20260927_v4/evidence/r19b/{fold}/MATCHED.npz") as z: ref = z["baseline"][:, 1].copy()
    arr = []
    for s in (260927, 260928):
        p = REPO/f"work/agent_dream_20260927_v4/evidence/r19b/{fold}/jobs/champion_expert_{s}/prediction.npz"
        if not p.exists() and fold == "dev2": p = REPO/f"work/structural_dream_20260927_r11_logsmooth/runs/dev2/jobs/champion_expert_{s}/prediction.npz"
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
def full(a):
    o = np.zeros(len(SUB))
    for ci, f in enumerate(FL):
        m = fc[SUB] == ci; o[m] = a[f][po[SUB][m]]
    return o
Ysub = y[SUB]; M6S = full(M6); MDV = 2*full(REF) - full(CH)
MEM = np.stack([full({f: t_of(k[0], k[1], f) for f in FL}) for k in MS])
def evaluate(w, a, k, crit):
    P = w*MDV + (1-w)*M6S
    b = {1: [], 2: [], 3: []}; lv = 0.0
    for seed in range(1, 7):
        bucket = 1 if seed <= 2 else (2 if seed <= 4 else 3)
        order = SUB[np.random.RandomState(seed).permutation(len(SUB))]
        for i in range(5):
            va_i = order[i::5]; tr_i = np.setdiff1d(SUB, va_i)
            va = np.isin(SUB, va_i); tr = np.isin(SUB, tr_i)
            if crit == "mae": sc = np.abs(MEM[:, tr]-Ysub[tr]).mean(1)
            else:
                parts = np.array_split(np.arange(tr.sum()), 3)
                sc = np.stack([np.abs(MEM[:, tr][:, p]-Ysub[tr][p]).mean(1) for p in parts]).max(0)
            pick = np.argsort(sc)[:k]; C = MEM[pick].mean(0)
            pred = (1-a)*P + a*C
            pred = pred - float(np.mean(pred[tr]-P[tr]))
            lv = max(lv, abs(float(np.mean(pred[va]-P[va]))))
            d = np.abs(Ysub[va]-pred[va]) - np.abs(Ysub[va]-P[va]); b[bucket].append(float(d.mean()))
    r = {"w": w, "alpha": a, "k": k, "crit": crit, "level": lv,
         "sel_neg": int(sum(1 for x in b[1] if x<0)), "sel_mean": float(np.mean(b[1])),
         "conf_neg": int(sum(1 for x in b[2] if x<0)), "conf_mean": float(np.mean(b[2])),
         "test_neg": int(sum(1 for x in b[3] if x<0)), "test_mean": float(np.mean(b[3]))}
    r["gate"] = bool(r["sel_neg"]>=8 and r["conf_neg"]>=8 and r["test_neg"]>=8 and lv < 0.01)
    r["penalised"] = float(r["sel_mean"] + 0.5*max(0.0, lv-0.01))   # policy objective
    r["hash"] = hashlib.sha256(json.dumps({kk: r[kk] for kk in ("w","alpha","k","crit")}, sort_keys=True).encode()).hexdigest()[:16]
    return r
# --- RRSI: load history, dedupe ---
seen = set(); hist = []
for p in [ROOT/"policy_ledger.jsonl", Z/"research"/"t2_deep_dive"/"t2dd2_ledger.jsonl", Z/"research"/"t2_deep_dive"/"t2dd3_ledger.jsonl"]:
    if p.exists():
        for ln in p.read_text(encoding="utf-8").splitlines():
            try: r = json.loads(ln)
            except Exception: continue
            if "sel_mean" in r:
                hist.append(r); seen.add((round(r.get("w", -1), 2), round(r.get("alpha", -1), 2), r.get("k", -1), r.get("crit", "mae")))
say("DREAM-RSI policy start: history=%d records, seen=%d configs" % (len(hist), len(seen)))
# --- Dream-RSI: response surface on history (linear + interaction terms) ---
H = np.array([[r.get("w",0), r.get("alpha",0), r.get("k",0), 1.0 if r.get("crit","mae")=="robust" else 0.0] for r in hist])
Yg = np.array([r["sel_mean"] for r in hist]); Yl = np.array([r.get("level", 0.0) for r in hist])
A = np.hstack([H, H[:, :3]**2, (H[:, :1]*H[:, 1:2]), (H[:, :1]*H[:, 2:3])])
coef_g, *_ = np.linalg.lstsq(A, Yg, rcond=None); coef_l, *_ = np.linalg.lstsq(A, Yl, rcond=None)
def predict(w, a, k, crit):
    h = np.array([w, a, k, 1.0 if crit=="robust" else 0.0]); vec = np.concatenate([h, h[:3]**2, [h[0]*h[1], h[0]*h[2]]])
    return float(vec @ coef_g), float(vec @ coef_l)
best_frontier = min((r["sel_mean"] + 0.5*max(0.0, r.get("level",0.0)-0.01)) for r in hist)
stall = 0
for batch in range(6):
    cand = []
    for w in np.arange(0.70, 0.86, 0.01):
        for a in (0.4, 0.5, 0.6):
            for k in (12, 16, 20, 23):
                for crit in ("mae", "robust"):
                    key = (round(w,2), a, k, crit)
                    if key in seen: continue
                    g, l = predict(w, a, k, crit)
                    score = g + 0.5*max(0.0, l-0.01)      # penalised predicted gain
                    cand.append((score, w, a, k, crit, g, l))
    cand.sort()
    if not cand:
        say("RRSI: proposal space exhausted -> stop"); break
    say("batch %d: hypothesis = joint level-penalised optimum exists near w~%.2f (predicted sel %+.4f, level %.4f)" % (batch, cand[0][1], cand[0][5], cand[0][6]))
    improved = False
    for score, w, a, k, crit, g, l in cand[:4]:
        r = evaluate(float(w), a, k, crit); seen.add((round(float(w),2), a, k, crit))
        with LEDGER.open("a", encoding="utf-8") as fh: fh.write(json.dumps(r)+"\n")
        say("  tried w%.2f a%.1f k%d %s -> sel %+.5f conf %+.5f test %+.5f level %.4f gate=%s penalised %+.5f" % (
            r["w"], r["alpha"], r["k"], r["crit"], r["sel_mean"], r["conf_mean"], r["test_mean"], r["level"], r["gate"], r["penalised"]))
        if r["penalised"] < best_frontier - 1e-4:
            best_frontier = r["penalised"]; improved = True
    if not improved:
        stall += 1; say("RRSI: no frontier improvement (stall %d/3)" % stall)
        if stall >= 3:
            say("RRSI: family stalled -> STOP and switch mechanism (as required)")
            break
    else:
        stall = 0
say("DREAM-RSI policy done; frontier=%.5f" % best_frontier)

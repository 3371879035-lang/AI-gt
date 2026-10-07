"""MULTI-DIRECTION self-sustaining loop (no model needed). Direction list rotates when one stalls:
  D1 median-of-topk        D2 trimmed-mean-of-topk   D3 sharpened pool-aug (gain>1)
  D4 tag-family sub-pools  D5 k/w/alpha random walk (pool-aug family)
All recipes use POOL MEMBERS ONLY (they have both fold caches and 322-row deployment predictions -> consistent).
Objective (fixed sign): obj = sel + 60*disp. Tickets are rebuilt whenever the frontier improves.
Runs until 2026-10-02 10:00."""
import json, sys, time, random, hashlib, zipfile
sys.path.insert(0, r"Z:\driver")
from _common import load_all, t_of
import numpy as np
from pathlib import Path
Z = Path("Z:/"); KIT = Z/"research"/"lineUnion"/"T5_union29_kit"/"model"
LOGF = Z/"logs"/"multi_loop.out.txt"; INBOX = Z/"INBOX_FOR_ASSISTANT.md"; LEDGER = Z/"research"/"multi_ledger.jsonl"
DEADLINE = time.mktime(time.strptime("2026-10-02 10:00:00", "%Y-%m-%d %H:%M:%S"))
def say(m):
    s = "[%s] %s" % (time.strftime("%m-%d %H:%M"), m); print(s, flush=True)
    with LOGF.open("a", encoding="utf-8") as fh: fh.write(s + chr(10))
def inbox_once(line):
    with INBOX.open("a", encoding="utf-8") as fh: fh.write(line + chr(10))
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
MDV = fa({f: ref_and_ch(f) for f in FL})
PARTS = []
for seed in range(1, 7):
    bucket = 1 if seed <= 2 else (2 if seed <= 4 else 3)
    order = SUB[np.random.RandomState(seed).permutation(len(SUB))]
    for i in range(5):
        va_i = order[i::5]; tr_i = np.setdiff1d(SUB, va_i)
        PARTS.append((bucket, np.isin(SUB, va_i), np.isin(SUB, tr_i)))
# ROBUST member ordering: worst-of-3-subfold MAE over the dev folds (matches the sweeps that found the frontier)
worst = []
for j in range(MEM.shape[0]):
    r = np.abs(MEM[j] - y[SUB])
    worst.append(max(float(r[FC[SUB] == 0].mean()), float(r[FC[SUB] == 1].mean()), float(r[FC[SUB] == 2].mean())))
ORDER = np.argsort(np.array(worst))
def build_pred(kind, w, a, k, extra=1.0, tag_filter=None):
    idx = list(ORDER[:k]) if tag_filter is None else [j for j in ORDER if MS[j][0] == tag_filter][:k]
    if not idx: return None, None
    sel = MEM[idx]
    if kind == "mean":   agg = sel.mean(0)
    elif kind == "median": agg = np.median(sel, 0)
    elif kind == "trim":
        S = np.sort(sel, 0); kk = max(0, int(0.2*len(idx))); agg = S[kk:len(idx)-kk].mean(0) if kk else S.mean(0)
    else: agg = sel.mean(0)
    base = w*MDV + (1-w)*P
    out = (1-a)*base + a*agg
    out = P + extra*(out - P)
    return out, idx
def evaluate(kind, w, a, k, extra=1.0, tag_filter=None):
    # VERIFIED protocol: member selection is redone INSIDE each partition on its train rows only
    base = w*MDV + (1-w)*P
    b = {1: [], 2: [], 3: []}; disp = 0.0
    for bucket, va, tr in PARTS:
        keep = np.arange(MEM.shape[0]) if tag_filter is None else np.array([j for j in range(MEM.shape[0]) if MS[j][0] == tag_filter])
        if len(keep) == 0: return None
        r = np.abs(MEM[keep][:, tr] - y[SUB][tr])
        parts = np.array_split(np.arange(tr.sum()), 3)
        worst = np.max([r[:, pp].mean(1) for pp in parts], axis=0) if kind == "robust" else r.mean(1)
        idx = keep[np.argsort(worst)[:k]]
        sel = MEM[idx]
        if kind == "median": agg = np.median(sel, 0)
        elif kind == "trim":
            S = np.sort(sel, 0); kk = max(0, int(0.2*len(idx))); agg = S[kk:len(idx)-kk].mean(0) if kk else S.mean(0)
        else: agg = sel.mean(0)
        W = P + extra*(((1-a)*base + a*agg) - P)
        s = W - float(np.mean(W[tr]-P[tr]))
        disp = max(disp, abs(float(np.mean(s[va]-P[va]))))
        b[bucket].append(float((np.abs(y[SUB][va]-s[va]) - np.abs(y[SUB][va]-P[va])).mean()))
    r = {"kind": kind, "w": w, "a": a, "k": k, "extra": extra, "tag": tag_filter, "disp": disp,
         "sel": float(np.mean(b[1])), "conf": float(np.mean(b[2])), "test": float(np.mean(b[3]))}
    r["neg"] = "%d/%d/%d" % (sum(1 for x in b[1] if x<0), sum(1 for x in b[2] if x<0), sum(1 for x in b[3] if x<0))
    r["obj"] = r["sel"] + 60.0*r["disp"]
    return r
if __name__ == "__main__":
    rng = random.Random(20261001)
    ref = evaluate("robust", 0.70, 0.40, 20, 1.0, None)
    say("SELF-CHECK w0.70 a0.40 k20 robust -> sel %+.5f test %+.5f disp %.4f (expected ~ -0.030 / ~0.038)" % (ref["sel"], ref["test"], ref["disp"]))
    best = None; stale = 0; rnd = 0
    while time.time() < DEADLINE:
        rnd += 1
        family = rnd % 5
        if family == 0: kind = "median"
        elif family == 1: kind = "trim"
        elif family == 2: kind = "mean"; extra = rng.choice([1.2, 1.4])
        elif family == 3: kind = "mean"
        else: kind = "mean"
        tagf = None
        if family == 3: tagf = rng.choice(["p3", "p6", "d3", "d4", "d5", "base"])
        w = round(rng.uniform(0.62, 0.76), 2); a = round(rng.uniform(0.25, 0.5), 2)
        k = rng.choice([12, 16, 20, 24, 29]); extra = rng.choice([1.0, 1.2, 1.4]) if family == 2 else 1.0
        r = evaluate(kind, w, a, k, extra, tagf)
        if r is None: continue
        with LEDGER.open("a", encoding="utf-8") as fh: fh.write(json.dumps(r) + chr(10))
        hit = ""
        if best is None or r["obj"] < best["obj"] - 1e-5:
            best = r; stale = 0
            if best["sel"] < -0.02 and best["neg"].count("10") >= 2 and best["disp"] <= 0.05:
                # deployment ticket from pool members only (consistent by construction)
                base6 = [m for m in mem if m["tag"] == "base"]
                def col(ms): return np.stack([np.load(KIT/"experts"/m["npz"])["pred"][:, 1] for m in ms]).mean(0)
                with np.load(KIT/"mdv2_time.npz") as z: mdv2 = z["base_time"].copy()
                t2 = np.genfromtxt(r"D:\AI+钢铁\T2_repro_kit\result.csv", delimiter=",", dtype=None, encoding="utf-8", names=True)
                t2t = np.array([float(x) for x in t2["pred_tap_time_len"]]); ids = [str(x) for x in t2["sample_id"]]
                iron = np.array([float(x) for x in np.genfromtxt(r"D:\AI+钢铁\T2_code_submission\model\champion_iron.csv", delimiter=",", dtype=None, encoding="utf-8", names=True)["pred_tap_iron"]])
                sel_members = [MS[j] for j in (ORDER[:best["k"]] if best["tag"] is None else [j for j in ORDER if MS[j][0] == best["tag"]][:best["k"]])]
                A = 0.5*(best["w"]*mdv2 + (1-best["w"])*col(base6)) + 0.5*col([m for m in mem if (m["tag"], m["seed"]) in sel_members])
                T = t2t + best["extra"]*(A - t2t)
                T = T - (T.mean() - t2t.mean())
                tag = "multi_%s_w%02d_a%02d_k%d_x%02d%s" % (best["kind"], int(best["w"]*100), int(best["a"]*100), best["k"], int(best["extra"]*10), ("_" + best["tag"]) if best["tag"] else "")
                out = Z/"research"/(tag + ".csv")
                with out.open("w", newline="", encoding="utf-8") as fh:
                    fh.write("sample_id,pred_tap_iron,pred_tap_time_len" + chr(10))
                    for sid, ir, tt in zip(ids, iron, T): fh.write("%s,%.10f,%.10f%s" % (sid, ir, tt, chr(10)))
                zp = Path(r"D:\AI+钢铁1")/("求放过_%s_bf_tap_predict_round2.zip" % tag)
                with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf: zf.write(out, "result.csv")
                hit = " | TICKET %s zip %s inner %s" % (tag, hashlib.sha256(zp.read_bytes()).hexdigest()[:16],
                                                        hashlib.sha256(zipfile.ZipFile(zp).read("result.csv")).hexdigest()[:16])
        else:
            stale += 1
        say("r%d [%s%s] w%.2f a%.2f k%d x%.1f disp %.4f sel %+.5f test %+.5f neg %s obj %+.5f%s" % (
            rnd, kind, ("/" + tagf) if tagf else "", w, a, k, extra, r["disp"], r["sel"], r["test"], r["neg"], r["obj"], hit))
        if rnd % 10 == 0:
            inbox_once("[%s] MULTI r%d best: %s%s w%.2f a%.2f k%d x%.1f disp %.4f sel %+.5f test %+.5f neg %s obj %+.5f%s" % (
                time.strftime("%m-%d %H:%M"), rnd, best["kind"], ("/" + best["tag"]) if best["tag"] else "", best["w"], best["a"],
                best["k"], best["extra"], best["disp"], best["sel"], best["test"], best["neg"], best["obj"], hit))
        time.sleep(45)
    say("MULTI loop done")

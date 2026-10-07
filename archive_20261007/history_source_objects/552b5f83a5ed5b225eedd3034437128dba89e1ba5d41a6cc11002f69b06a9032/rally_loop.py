"""SELF-SUSTAINING search loop (no model in the loop). Proposes configs inside the only officially-validated family
(level-controlled shape change), evaluates them with the receipt-informed objective (shape - 60*level), keeps the
frontier, rebuilds a submission ticket whenever the frontier improves, and appends a DEDUPED line to INBOX.
Runs until the deadline (default 2026-10-02 10:00) or until N rounds."""
import json, sys, time, hashlib, zipfile, random
sys.path.insert(0, r"Z:\driver")
from _common import load_all, t_of
import numpy as np
from pathlib import Path
Z = Path("Z:/"); KIT = Z/"research"/"lineUnion"/"T5_union29_kit"/"model"
LOGF = Z/"logs"/"rally_loop.out.txt"; INBOX = Z/"INBOX_FOR_ASSISTANT.md"; LEDGER = Z/"research"/"rally_ledger.jsonl"
DEADLINE = time.mktime(time.strptime("2026-10-02 10:00:00", "%Y-%m-%d %H:%M:%S"))
def say(m):
    s = "[%s] %s" % (time.strftime("%m-%d %H:%M"), m); print(s, flush=True)
    with LOGF.open("a", encoding="utf-8") as fh: fh.write(s + chr(10))
_last = {"line": None}
def inbox_once(line):
    if line == _last["line"]: return
    _last["line"] = line
    with INBOX.open("a", encoding="utf-8") as fh: fh.write(line + chr(10))
FL = ("dev0","dev1","dev2")
X, names, Y, parent_t, cover, folds, n = load_all()
y = Y[:, 1]; SUB = np.where(np.isfinite(parent_t))[0]
mem = json.loads((KIT/"members.json").read_text(encoding="utf-8"))
MS = [(m["tag"], m["seed"]) for m in mem]
fc = np.full(n, -1); po = np.full(n, -1)
for ci, f in enumerate(FL):
    fi = np.asarray(folds[f]["valid"]); fc[fi] = ci; po[fi] = np.arange(len(fi))
def full(a):
    o = np.zeros(len(SUB))
    for ci, f in enumerate(FL):
        m = fc[SUB] == ci; o[m] = a[f][po[SUB][m]]
    return o
M6F = full({f: np.stack([t_of(t, s, f) for t, s in (("base",260927),("base",260928),("base",260931),("base",260932),("base",260933),("base",260934))]).mean(0) for f in FL})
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
MDVF = full({f: ref_and_ch(f) for f in FL})
PARTS = []
for seed in range(1, 7):
    bucket = 1 if seed <= 2 else (2 if seed <= 4 else 3)
    order = SUB[np.random.RandomState(seed).permutation(len(SUB))]
    for i in range(5):
        va_i = order[i::5]; tr_i = np.setdiff1d(SUB, va_i)
        PARTS.append((bucket, np.isin(SUB, va_i), np.isin(SUB, tr_i)))
def evaluate(w, a, k, crit):
    P = w*MDVF + (1-w)*M6F
    b = {1: [], 2: [], 3: []}; lv = 0.0
    for bucket, va, tr in PARTS:
        if crit == "robust":
            parts = np.array_split(np.arange(tr.sum()), 3)
            sc = np.stack([np.abs(MEM[:, tr][:, p]-y[SUB][tr][p]).mean(1) for p in parts]).max(0)
        else:
            sc = np.abs(MEM[:, tr]-y[SUB][tr]).mean(1)
        pick = np.argsort(sc)[:k]
        pred = (1-a)*P + a*MEM[pick].mean(0)
        pred = pred - float(np.mean(pred[tr]-P[tr]))
        lv = max(lv, abs(float(np.mean(pred[va]-P[va]))))
        b[bucket].append(float((np.abs(y[SUB][va]-pred[va]) - np.abs(y[SUB][va]-P[va])).mean()))
    r = {"w": w, "a": a, "k": k, "crit": crit, "level": lv,
         "sel": float(np.mean(b[1])), "conf": float(np.mean(b[2])), "test": float(np.mean(b[3]))}
    r["neg"] = "%d/%d/%d" % (sum(1 for x in b[1] if x < 0), sum(1 for x in b[2] if x < 0), sum(1 for x in b[3] if x < 0))
    r["obj"] = r["sel"] + 60.0*lv   # FIXED: dispersion is a PENALTY (was subtracted -> rewarded dispersion)
    return r
def build_ticket(r):
    base6 = [m for m in mem if m["tag"] == "base"]
    sc = []
    for m in mem:
        pm = np.full(n, np.nan)
        for f in FL:
            arr = t_of(m["tag"], m["seed"], f)
            if arr is not None: pm[np.asarray(folds[f]["valid"])] = arr
        rr = np.full(n, np.nan)
        for f in FL:
            va = np.asarray(folds[f]["valid"]); rr[va] = np.abs(pm[va]-y[va])
        parts = np.array_split(SUB, 3)
        sc.append((float(np.max([np.nanmean(rr[p]) for p in parts])), m))
    sc.sort(key=lambda t: t[0]); ranked = [m for _, m in sc]
    def col(ms): return np.stack([np.load(KIT/"experts"/m["npz"])["pred"][:, 1] for m in ms]).mean(0)
    with np.load(KIT/"mdv2_time.npz") as z: mdv2 = z["base_time"].copy()
    t2 = np.genfromtxt(r"D:\AI+钢铁\T2_repro_kit\result.csv", delimiter=",", dtype=None, encoding="utf-8", names=True)
    t2_time = np.array([float(x) for x in t2["pred_tap_time_len"]]); ids = [str(x) for x in t2["sample_id"]]
    iron = np.array([float(x) for x in np.genfromtxt(r"D:\AI+钢铁\T2_code_submission\model\champion_iron.csv", delimiter=",", dtype=None, encoding="utf-8", names=True)["pred_tap_iron"]])
    P = r["w"]*mdv2 + (1-r["w"])*col(base6)
    raw = (1-r["a"])*P + r["a"]*col(ranked[:r["k"]])
    T = raw - (raw.mean() - t2_time.mean())
    tag = "rally_w%02d_a%02d_k%d_%s" % (int(r["w"]*100), int(r["a"]*100), r["k"], r["crit"])
    out = Z/"research"/(tag + ".csv")
    with out.open("w", newline="", encoding="utf-8") as fh:
        fh.write("sample_id,pred_tap_iron,pred_tap_time_len" + chr(10))
        for sid, ir, tt in zip(ids, iron, T): fh.write("%s,%.10f,%.10f%s" % (sid, ir, tt, chr(10)))
    zp = Path(r"D:\AI+钢铁1")/("求放过_%s_bf_tap_predict_round2.zip" % tag)
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf: zf.write(out, "result.csv")
    return tag, hashlib.sha256(zp.read_bytes()).hexdigest()[:16], hashlib.sha256(zipfile.ZipFile(zp).read("result.csv")).hexdigest()[:16]
if __name__ == "__main__":
    rng = random.Random(20261001)
    best = None
    rnd = 0
    while time.time() < DEADLINE:
        rnd += 1
        if best is None:
            cfgs = [(0.74,0.45,16,"robust"), (0.70,0.40,20,"robust"), (0.70,0.40,16,"robust"), (0.70,0.35,20,"robust")]
        else:
            cfgs = []
            for _ in range(6):
                w = min(0.76, max(0.66, best["w"] + rng.uniform(-0.02, 0.02)))
                a = min(0.55, max(0.28, best["a"] + rng.uniform(-0.05, 0.05)))
                k = int(min(29, max(10, best["k"] + rng.choice([-4,-2,0,2,4]))))
                cfgs.append((round(w,2), round(a,2), k, rng.choice(["mae","robust"])))
            cfgs += [(0.68,rng.choice([0.35,0.40]),rng.choice([16,20]),"robust")]
        got = None
        for (w,a,k,c) in cfgs:
            try: r = evaluate(w,a,k,c)
            except Exception as e: say("eval err %s" % str(e)[:60]); continue
            if got is None or r["obj"] < got["obj"]: got = r
        with LEDGER.open("a", encoding="utf-8") as fh: fh.write(json.dumps(got) + chr(10))
        hit = ""
        if best is None or got["obj"] < best["obj"] - 1e-5:
            best = got
            if best["sel"] < 0 and best["neg"].count("10") >= 2 and best["level"] < 0.055:
                tag, zs, is_ = build_ticket(best)
                hit = " | TICKET %s zip %s inner %s" % (tag, zs, is_)
        say("round %d best w%.2f a%.2f k%d %s level %.4f sel %+.5f test %+.5f neg %s obj %+.5f%s" % (
            rnd, best["w"], best["a"], best["k"], best["crit"], best["level"], best["sel"], best["test"], best["neg"], best["obj"], hit))
        inbox_once("[%s] RALLY round %d: best w%.2f a%.2f k%d %s level %.4f sel %+.5f test %+.5f neg %s%s" % (
            time.strftime("%m-%d %H:%M"), rnd, best["w"], best["a"], best["k"], best["crit"], best["level"], best["sel"], best["test"], best["neg"], hit))
        time.sleep(120)
    say("RALLY loop done (deadline reached)")

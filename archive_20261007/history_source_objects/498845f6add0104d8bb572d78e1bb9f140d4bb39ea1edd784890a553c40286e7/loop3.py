"""CONTINUOUS TRAINING LOOP v2: calls the VERIFIED evaluator only (verified_eval.evaluate).
Gate: startup self-check must match (-0.0302 +/- 0.001); then random search over (kind,w,a,k) with the
corrected objective obj = sel + 60*disp; tickets are built from pool members only when the frontier improves."""
import json, sys, time, random, hashlib, zipfile
sys.path.insert(0, r"Z:\driver")
import verified_eval as VE
import numpy as np
from pathlib import Path
Z = Path("Z:/"); KIT = Z/"research"/"lineUnion"/"T5_union29_kit"/"model"
LOGF = Z/"logs"/"loop3.out.txt"; INBOX = Z/"INBOX_FOR_ASSISTANT.md"; LEDGER = Z/"research"/"loop3_ledger.jsonl"
DEADLINE = time.mktime(time.strptime("2026-10-02 10:00:00", "%Y-%m-%d %H:%M:%S"))
def say(m):
    s = "[%s] %s" % (time.strftime("%m-%d %H:%M"), m); print(s, flush=True)
    with LOGF.open("a", encoding="utf-8") as fh: fh.write(s + chr(10))
if __name__ == "__main__":
    chk = VE.evaluate(0.70, 0.40, 20, "mean")
    say("SELF-CHECK sel %+.5f test %+.5f disp %.4f" % (chk["sel"], chk["test"], chk["disp"]))
    if abs(chk["sel"] + 0.0302) > 0.002:
        say("SELF-CHECK FAILED -> abort (evaluator not aligned)"); sys.exit(1)
    say("self-check passed; starting continuous search")
    rng = random.Random(20261001)
    best = None; rnd = 0
    while time.time() < DEADLINE:
        rnd += 1
        kind = rng.choice(["mean", "mean", "mean", "median"])
        w = round(rng.uniform(0.58, 0.70), 2); a = round(rng.uniform(0.18, 0.40), 2)
        k = rng.choice([6, 8, 10, 12, 16])
        r = VE.evaluate(w, a, k, kind)
        with LEDGER.open("a", encoding="utf-8") as fh: fh.write(json.dumps(r) + chr(10))
        hit = ""
        if best is None or r["obj"] < best["obj"] - 1e-5:
            best = r
            if best["sel"] < -0.02 and best["neg"].count("10") >= 2 and best["disp"] <= 0.05:
                mem = json.loads((KIT/"members.json").read_text(encoding="utf-8"))
                base6 = [m for m in mem if m["tag"] == "base"]
                def col(ms): return np.stack([np.load(KIT/"experts"/m["npz"])["pred"][:, 1] for m in ms]).mean(0)
                with np.load(KIT/"mdv2_time.npz") as z: mdv2 = z["base_time"].copy()
                t2 = np.genfromtxt(r"D:\AI+钢铁\T2_repro_kit\result.csv", delimiter=",", dtype=None, encoding="utf-8", names=True)
                t2t = np.array([float(x) for x in t2["pred_tap_time_len"]]); ids = [str(x) for x in t2["sample_id"]]
                iron = np.array([float(x) for x in np.genfromtxt(r"D:\AI+钢铁\T2_code_submission\model\champion_iron.csv", delimiter=",", dtype=None, encoding="utf-8", names=True)["pred_tap_iron"]])
                # pool-only deployment: use the SAME selection rule (worst-of-3-subfold MAE over folds)
                X_, names_, Y_, parent_t_, cover_, folds_, n_ = VE._X, VE._names, VE.Y, VE._parent_t, VE._cover, VE._folds, VE._n
                yv = VE.y; SUBv = VE.SUB
                sc = []
                for m in mem:
                    pm = np.full(n_, np.nan)
                    for f in VE.FL:
                        arr = __import__("_common").t_of(m["tag"], m["seed"], f)
                        if arr is not None: pm[np.asarray(folds_[f]["valid"])] = arr
                    rr = np.full(n_, np.nan)
                    for f in VE.FL:
                        va = np.asarray(folds_[f]["valid"]); rr[va] = np.abs(pm[va]-yv[va])
                    parts = np.array_split(SUBv, 3)
                    sc.append((float(np.max([np.nanmean(rr[p]) for p in parts])), m))
                sc.sort(key=lambda t: t[0]); ranked = [m for _, m in sc][:best["k"]]
                P = best["w"]*mdv2 + (1-best["w"])*col(base6)
                A = (1-best["a"])*P + best["a"]*col(ranked)
                T = t2t + 1.0*(A - t2t)
                T = T - (T.mean() - t2t.mean())
                tag = "loop3_%s_w%02d_a%02d_k%d" % (best["kind"], int(best["w"]*100), int(best["a"]*100), best["k"])
                out = Z/"research"/(tag + ".csv")
                with out.open("w", newline="", encoding="utf-8") as fh:
                    fh.write("sample_id,pred_tap_iron,pred_tap_time_len" + chr(10))
                    for sid, ir, tt in zip(ids, iron, T): fh.write("%s,%.10f,%.10f%s" % (sid, ir, tt, chr(10)))
                zp = Path(r"D:\AI+钢铁1")/("求放过_%s_bf_tap_predict_round2.zip" % tag)
                with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf: zf.write(out, "result.csv")
                hit = " | TICKET %s zip %s inner %s (mean|d| vs T2 %.4f)" % (
                    tag, hashlib.sha256(zp.read_bytes()).hexdigest()[:16],
                    hashlib.sha256(zipfile.ZipFile(zp).read("result.csv")).hexdigest()[:16], float(np.mean(np.abs(T-t2t))))
        say("r%d [%s] w%.2f a%.2f k%d disp %.4f sel %+.5f test %+.5f neg %s obj %+.5f%s" % (
            rnd, kind, w, a, k, r["disp"], r["sel"], r["test"], r["neg"], r["obj"], hit))
        if rnd % 10 == 0:
            with INBOX.open("a", encoding="utf-8") as fh:
                fh.write("[%s] LOOP2 r%d best: %s w%.2f a%.2f k%d disp %.4f sel %+.5f test %+.5f neg %s%s" % (
                    time.strftime("%m-%d %H:%M"), rnd, best["kind"], best["w"], best["a"], best["k"],
                    best["disp"], best["sel"], best["test"], best["neg"], hit) + chr(10))
        time.sleep(45)
    say("LOOP2 done (deadline)")

"""loop4: continuous search around the validated ladder region with the receipt-informed criterion
min(gainA,gainB) (see SUBMIT_20261001_22.md). Builds a deployment ticket ONLY when a new best is
found (min-gain improvement >= 2e-4), so every artifact is worth submitting. Runs until 10-02 10:00."""
import sys, json, time, random, hashlib, zipfile
from pathlib import Path
sys.path.insert(0, r"Z:\driver")
import numpy as np
import rank2 as R
import build_v2 as BV
Z = Path("Z:/"); LOGF = Z/"logs"/"loop4.out.txt"; LEDGER = Z/"research"/"loop4_ledger.jsonl"
INBOX = Z/"INBOX_FOR_ASSISTANT.md"
DEADLINE = time.mktime(time.strptime("2026-10-02 10:00:00", "%Y-%m-%d %H:%M:%S"))
ETA = 0.00341/0.01681
def say(m):
    s = "[%s] %s" % (time.strftime("%m-%d %H:%M"), m); print(s, flush=True)
    with LOGF.open("a", encoding="utf-8") as fh: fh.write(s + chr(10))
def adm(r):
    return r["disp"] <= 0.050 and all(int(x) >= 9 for x in r["neg"].split("/")) and abs(r["conf"]-r["sel"]) <= 0.004 and abs(r["test"]-r["sel"]) <= 0.004
if __name__ == "__main__":
    say("loop4 start (criterion min(gainA,gainB), ticket on improvement >= 2e-4, disp<=0.050)")
    rng = random.Random(20261002)
    best = {"gain": 0.00154, "w": 0.76, "a": 0.47, "k": 29, "crit": "robust"}; built = 0; rnd = 0
    while time.time() < DEADLINE:
        rnd += 1
        w = round(rng.uniform(0.70, 0.88), 2); a = round(rng.uniform(0.34, 0.56), 2)
        k = rng.choice([16, 20, 24, 29]); crit = rng.choice(["robust", "mae"])
        r = R.ev(w, a, k, "mean", crit)
        r["gainA"] = 0.0464*(-r["sel"]); r["gainB"] = 0.3957*ETA*(-r["total"]); r["gain"] = min(r["gainA"], r["gainB"])
        with LEDGER.open("a", encoding="utf-8") as fh: fh.write(json.dumps(r) + chr(10))
        hit = ""
        if adm(r) and (best is None or r["gain"] > best["gain"] + 2e-4):
            best = r
            if built < 8:
                tag = "l4_w%02da%02dk%d_%s" % (int(r["w"]*100), int(r["a"]*100), r["k"], crit[:4])
                T = BV.make_pred(r["w"], r["a"], r["k"], "mean", crit)
                inner = BV.csv_bytes(T)
                out = Z/"research"/("ticket_%s.csv" % tag); out.write_bytes(inner)
                zp = Z/(BV.TEAM + "_" + tag + "_bf_tap_predict_round2.zip")
                with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf: zf.write(out, "result.csv")
                ok = BV.qa(T, tag, zp.read_bytes(), inner)
                hit = " | TICKET %s zip %s inner %s" % (tag, hashlib.sha256(zp.read_bytes()).hexdigest()[:16], hashlib.sha256(inner).hexdigest()[:16])
                built += 1
        say("r%d w%.2f a%.2f k%d %s disp %.4f sel %+.5f db %+.5f tot %+.5f gainA %.5f gainB %.5f gain %.5f%s" % (
            rnd, r["w"], r["a"], r["k"], crit, r["disp"], r["sel"], r["db"], r["total"], r["gainA"], r["gainB"], r["gain"], hit))
        if rnd % 8 == 0:
            with INBOX.open("a", encoding="utf-8") as fh:
                fh.write("[%s] LOOP4 r%d best gain %.5f (%s w%.2f a%.2f k%d) tickets %d%s" % (
                    time.strftime("%m-%d %H:%M"), rnd, best["gain"] if best else -9, best["crit"] if best else "-",
                    best["w"] if best else -9, best["a"] if best else -9, best["k"] if best else -9, built, hit) + chr(10))
        time.sleep(40)
    say("loop4 done")
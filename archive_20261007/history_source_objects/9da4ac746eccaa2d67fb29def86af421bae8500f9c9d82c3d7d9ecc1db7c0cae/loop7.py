"""loop7: two-mode search under the 3-receipt model.
 A) exploit: low-db region (w .50-.66, a .30-.55, k 24-29) - build ticket on gain3 improvement.
 B) lottery: high-shape region (w .72-.90) - build at most 3 tickets with |sel|>=0.052, disp<=0.052.
Deadline 2026-10-04 10:00. Never submits anything."""
import sys, json, time, random, hashlib, zipfile
from pathlib import Path
sys.path.insert(0, r"Z:\driver")
import numpy as np
import rank2 as R
import build_v2 as BV
Z = Path("Z:/"); LOGF = Z/"logs"/"loop7.out.txt"; LEDGER = Z/"research"/"loop7_ledger.jsonl"
INBOX = Z/"INBOX_FOR_ASSISTANT.md"; MT = 126.3738
DEADLINE = time.mktime(time.strptime("2026-10-04 10:00:00", "%Y-%m-%d %H:%M:%S"))
def say(m):
    s = "[%s] %s" % (time.strftime("%m-%d %H:%M"), m); print(s, flush=True)
    with LOGF.open("a", encoding="utf-8") as fh: fh.write(s + chr(10))
def gain3(r): return -50.0*(0.314*r["sel"]+0.484*r["db"])/MT
def build_ticket(w, a, k, kind, crit, tag):
    T = BV.make_pred(w, a, k, kind, crit); inner = BV.csv_bytes(T)
    out = Z/"research"/("ticket_%s.csv" % tag); out.write_bytes(inner)
    zp = Z/(BV.TEAM + "_" + tag + "_bf_tap_predict_round2.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf: zf.write(out, "result.csv")
    ok = BV.qa(T, tag, zp.read_bytes(), inner)
    return hashlib.sha256(zp.read_bytes()).hexdigest()[:16], hashlib.sha256(inner).hexdigest()[:16], ok
if __name__ == "__main__":
    say("loop7 start (A exploit gain3>0.00167+2e-4 disp<=0.048 | B lottery |sel|>=0.052 disp<=0.052, max 3)")
    rng = random.Random(20261002); bestA = 0.00167; bestB = 0.0; builtB = 0; rnd = 0
    while time.time() < DEADLINE:
        rnd += 1; mode = "A" if rnd % 3 else "B"
        if mode == "A":
            w = round(rng.uniform(0.50, 0.66), 2); a = round(rng.uniform(0.30, 0.55), 2)
            k = rng.choice([24, 26, 28, 29]); crit = rng.choice(["robust", "mae"]); kind = "mean"
        else:
            w = round(rng.uniform(0.72, 0.90), 2); a = round(rng.uniform(0.35, 0.55), 2)
            k = rng.choice([24, 29]); crit = rng.choice(["robust", "mae"]); kind = "mean"
        r = R.ev(w, a, k, kind, crit); r["gain3"] = gain3(r); r["mode"] = mode
        r["abs_sel"] = -r["sel"]
        with LEDGER.open("a", encoding="utf-8") as fh: fh.write(json.dumps(r) + chr(10))
        hit = ""
        neg_ok = all(int(x) >= 9 for x in r["neg"].split("/"))
        if mode == "A" and neg_ok and r["disp"] <= 0.048 and r["gain3"] > bestA + 2e-4:
            bestA = r["gain3"]
            tag = "l7a_w%02da%02dk%d_%s" % (int(w*100), int(a*100), k, crit[:4])
            zh, ih, ok = build_ticket(w, a, k, kind, crit, tag)
            hit = " | TICKET %s zip %s inner %s ok %s" % (tag, zh, ih, ok)
        if mode == "B" and neg_ok and r["disp"] <= 0.052 and r["abs_sel"] >= 0.052 and r["abs_sel"] > bestB + 0.002 and builtB < 3:
            bestB = r["abs_sel"]; builtB += 1
            tag = "l7b_w%02da%02dk%d_%s" % (int(w*100), int(a*100), k, crit[:4])
            zh, ih, ok = build_ticket(w, a, k, kind, crit, tag)
            hit = " | LOTTERY %s zip %s inner %s ok %s" % (tag, zh, ih, ok)
        say("%s r%d w%.2f a%.2f k%d %s disp %.4f sel %+.5f db %+.5f gain3 %+.5f neg %s%s" % (
            mode, rnd, w, a, k, crit, r["disp"], r["sel"], r["db"], r["gain3"], r["neg"], hit))
        if rnd % 10 == 0:
            with INBOX.open("a", encoding="utf-8") as fh:
                fh.write("[%s] LOOP7 r%d bestA %.5f bestB |sel| %.5f (ticketsB %d)%s" % (
                    time.strftime("%m-%d %H:%M"), rnd, bestA, bestB, builtB, hit) + chr(10))
        time.sleep(35)
    say("loop7 done")
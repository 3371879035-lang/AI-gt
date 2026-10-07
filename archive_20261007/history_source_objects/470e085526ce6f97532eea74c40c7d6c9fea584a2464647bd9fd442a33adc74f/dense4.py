"""Dense sweep v4 (VERIFIED evaluator): dense grid around the working region.
Rank = expected official gain 0.0464*(-sel), admissible iff disp<=0.052, neg>=9/9/9,
|conf-sel|<=0.004, |test-sel|<=0.004.  Writes JSONL + final JSON + INBOX note."""
import sys, json, time
sys.path.insert(0, r"Z:\driver")
import verified_eval as VE
import numpy as np
from pathlib import Path
Z = Path("Z:/"); LOGF = Z/"logs"/"dense4.out.txt"
LEDGER = Z/"research"/"dense4.jsonl"; OUTJSON = Z/"research"/"dense4.json"
INBOX = Z/"INBOX_FOR_ASSISTANT.md"
def say(m):
    s = "[%s] %s" % (time.strftime("%m-%d %H:%M:%S"), m); print(s, flush=True)
    with LOGF.open("a", encoding="utf-8") as fh: fh.write(s + chr(10))
def admissible(r):
    if r["disp"] > 0.052: return False
    for c in r["neg"].split("/"):
        if int(c) < 9: return False
    if abs(r["conf"] - r["sel"]) > 0.004: return False
    if abs(r["test"] - r["sel"]) > 0.004: return False
    return True
if __name__ == "__main__":
    grids = []
    for w in [round(0.68 + 0.01*i, 2) for i in range(13)]:
        for a in [round(0.36 + 0.02*j, 2) for j in range(10)]:
            for k in (12, 16, 20, 24, 29):
                for kind in ("mean", "median"): grids.append((w, a, k, kind))
    for w in [round(0.56 + 0.02*i, 2) for i in range(8)]:
        for a in [round(0.16 + 0.02*j, 2) for j in range(13)]:
            for k in (6, 8, 10, 12, 16, 24):
                for kind in ("mean", "median"): grids.append((w, a, k, kind))
    say("dense4: %d configs" % len(grids))
    res = []
    t0 = time.time()
    with LEDGER.open("w", encoding="utf-8") as fh:
        for i, (w, a, k, kind) in enumerate(grids):
            r = VE.evaluate(w, a, k, kind)
            r["gain"] = 0.0464 * (-r["sel"]); r["adm"] = admissible(r)
            res.append(r)
            fh.write(json.dumps(r) + chr(10))
            if (i+1) % 200 == 0:
                say("%d/%d done (%.0fs)" % (i+1, len(grids), time.time()-t0))
    adm = [r for r in res if r["adm"]]
    adm.sort(key=lambda r: (-r["gain"], r["disp"]))
    say("total %d, admissible %d (%.0fs)" % (len(res), len(adm), time.time()-t0))
    for r in adm[:15]:
        say("ADM [%s] w%.2f a%.2f k%d straight disp %.4f sel %+.5f conf %+.5f test %+.5f neg %s gain %.5f" % (
            r["kind"], r["w"], r["a"], r["k"], r["disp"], r["sel"], r["conf"], r["test"], r["neg"], r["gain"]))
    OUTJSON.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    with INBOX.open("a", encoding="utf-8") as fh:
        fh.write("[%s] DENSE4: %d configs, %d admissible; best %s w%.2f a%.2f k%d disp %.4f sel %+.5f (gain %.5f)" % (
            time.strftime("%m-%d %H:%M"), len(res), len(adm), adm[0]["kind"], adm[0]["w"], adm[0]["a"], adm[0]["k"],
            adm[0]["disp"], adm[0]["sel"], adm[0]["gain"]) + chr(10))
    say("dense4 done")

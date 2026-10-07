"""dense5: wider dense grid (w up to 0.86) over the pool-augmentation family with both ranking
criteria, ranked by mean(gainA,gainB) (see rank2.py for definitions). Writes JSONL + JSON."""
import sys, json, time
sys.path.insert(0, r"Z:\driver")
import numpy as np
import rank2 as R
Z = r"Z:\research"
LOGF = Z + r"\dense5.out.txt"
def say(m):
    s = "[%s] %s" % (time.strftime("%m-%d %H:%M:%S"), m); print(s, flush=True)
    with open(LOGF, "a", encoding="utf-8") as fh: fh.write(s + chr(10))
if __name__ == "__main__":
    grid = []
    for w in [round(0.66 + 0.01*i, 2) for i in range(21)]:
        for a in [round(0.30 + 0.05*j, 2) for j in range(6)]:
            for k in (12, 16, 20, 24, 29):
                for kind in ("mean", "median"):
                    for crit in ("robust", "mae"):
                        grid.append((w, a, k, kind, crit))
    say("dense5: %d configs" % len(grid))
    eta = 0.00341/0.01681
    res = []; t0 = time.time()
    with open(Z + r"\dense5.jsonl", "w", encoding="utf-8") as fh:
        for i, c in enumerate(grid):
            r = R.ev(*c)
            r["gainA"] = 0.0464*(-r["sel"]); r["gainB"] = 0.3957*eta*(-r["total"])
            try:
                r["neg_ok"] = all(int(x) >= 9 for x in r["neg"].split("/"))
            except Exception:
                r["neg_ok"] = False
            res.append(r); fh.write(json.dumps(r) + chr(10))
            if (i+1) % 250 == 0: say("%d/%d (%.0fs)" % (i+1, len(grid), time.time()-t0))
    adm = [r for r in res if r["disp"] <= 0.052 and r["neg_ok"] and abs(r["conf"]-r["sel"]) <= 0.004 and abs(r["test"]-r["sel"]) <= 0.004]
    adm.sort(key=lambda r: -0.5*(r["gainA"]+r["gainB"]))
    say("total %d adm %d (%.0fs)" % (len(res), len(adm), time.time()-t0))
    for r in adm[:25]:
        say("w%.2f a%.2f k%d %s/%s disp %.4f sel %+.5f db %+.5f tot %+.5f A %.5f B %.5f m %.5f" % (
            r["w"], r["a"], r["k"], r["kind"][:2], r["crit"][:4], r["disp"], r["sel"], r["db"], r["total"],
            r["gainA"], r["gainB"], 0.5*(r["gainA"]+r["gainB"])))
    json.dump(res, open(Z + r"\dense5.json", "w", encoding="utf-8"), ensure_ascii=False)
    say("dense5 done")
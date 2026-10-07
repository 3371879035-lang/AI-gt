"""bolder4: exhaustive fine sweep of the low-db region (w .48-.66, a .20-.60 step .02, k in 20..29,
mean/median, robust/mae), ranked by the 3-receipt model gain. Writes bolder4.json + log."""
import sys, json, time
sys.path.insert(0, r"Z:\driver")
import numpy as np
import rank2 as R
Z = r"Z:\research"; LOGF = Z + r"\bolder4.out.txt"; MT = 126.3738
def say(m):
    s = "[%s] %s" % (time.strftime("%H:%M:%S"), m); print(s, flush=True)
    with open(LOGF, "a", encoding="utf-8") as fh: fh.write(s + chr(10))
if __name__ == "__main__":
    res = []; t0 = time.time(); n = 0
    ws = [round(0.48+0.01*i, 2) for i in range(19)]
    as_ = [round(0.20+0.02*j, 2) for j in range(21)]
    for w in ws:
        for a in as_:
            for k in (20, 22, 24, 26, 28, 29):
                for kind in ("mean", "median"):
                    for crit in ("robust", "mae"):
                        r = R.ev(w, a, k, kind, crit); n += 1
                        if r["disp"] <= 0.048 and all(int(x) >= 9 for x in r["neg"].split("/")):
                            r["g3"] = -50.0*(0.314*r["sel"]+0.484*r["db"])/MT
                            r["g2"] = -50.0*(0.4766*r["sel"]+0.8006*r["db"])/MT
                            res.append(r)
        say("w=%.2f done (%d, %.0fs)" % (w, n, time.time()-t0))
    res.sort(key=lambda r: -r["g3"])
    say("admissible %d; top15 by fit3:" % len(res))
    for r in res[:15]:
        say("w%.2f a%.2f k%d %s/%s disp %.4f sel %+.5f db %+.5f | fit3 %+.5f fit2 %+.5f" % (
            r["w"], r["a"], r["k"], r["kind"][:4], r["crit"][:4], r["disp"], r["sel"], r["db"], r["g3"], r["g2"]))
    json.dump(res, open(Z + r"\bolder4.json", "w", encoding="utf-8"), ensure_ascii=False)
    say("saved bolder4.json")
"""fine6: ultra-fine (w,a) grid at k=29 + k-refinement around the best, using the verified evaluator.
Ranks by min(gainA,gainB); writes research/fine6.json"""
import sys, json, time
sys.path.insert(0, r"Z:\driver")
import numpy as np
import rank2 as R
Z = r"Z:\research"; LOGF = Z + r"\fine6.out.txt"
ETA = 0.00341/0.01681
def say(m):
    s = "[%s] %s" % (time.strftime("%m-%d %H:%M:%S"), m); print(s, flush=True)
    with open(LOGF, "a", encoding="utf-8") as fh: fh.write(s + chr(10))
def adj(r):
    r["gainA"] = 0.0464*(-r["sel"]); r["gainB"] = 0.3957*ETA*(-r["total"]); r["gain"] = min(r["gainA"], r["gainB"])
    return r
if __name__ == "__main__":
    res = []; t0 = time.time()
    ws = [round(0.70 + 0.005*i, 3) for i in range(33)]
    as_ = [round(0.36 + 0.01*j, 2) for j in range(17)]
    say("fine6 phase1: %d configs (k=29)" % (len(ws)*len(as_)))
    for w in ws:
        for a in as_:
            res.append(adj(R.ev(w, a, 29, "mean", "robust")))
    def admiss(r):
        return r["disp"] <= 0.050 and all(int(x) >= 9 for x in r["neg"].split("/"))
    A = sorted([r for r in res if admiss(r)], key=lambda r: -r["gain"])
    say("phase1 done %.0fs; top5:" % (time.time()-t0))
    for r in A[:5]: say("  w%.3f a%.2f k29 disp %.4f sel %+.5f db %+.5f gain %.5f" % (r["w"], r["a"], r["disp"], r["sel"], r["db"], r["gain"]))
    say("fine6 phase2: k-refinement around top8")
    for r0 in A[:8]:
        for k in (20, 22, 24, 26, 28, 29):
            if k == 29: continue
            res.append(adj(R.ev(r0["w"], r0["a"], k, "mean", "robust")))
    A = sorted([r for r in res if admiss(r)], key=lambda r: -r["gain"])
    say("fine6 done %.0fs; top12:" % (time.time()-t0))
    for r in A[:12]:
        say("  w%.3f a%.2f k%d %s disp %.4f sel %+.5f db %+.5f tot %+.5f A %.5f B %.5f gain %.5f" % (
            r["w"], r["a"], r["k"], r["crit"], r["disp"], r["sel"], r["db"], r["total"], r["gainA"], r["gainB"], r["gain"]))
    json.dump(res, open(Z + r"\fine6.json", "w", encoding="utf-8"), ensure_ascii=False)
    say("saved fine6.json")
"""bolder1: rescore the whole config space with the 3-receipt model
   dMAE_off = 0.314*sel + 0.484*db,  score_gain = -50/MT*dMAE_off.
Sweeps the low-w region (w<=0.66) not covered by dense5, merges dense5.json, ranks by model gain."""
import sys, json, time
sys.path.insert(0, r"Z:\driver")
import numpy as np
import rank2 as R
Z = r"Z:\research"; LOGF = Z + r"\bolder1.out.txt"
MT = 126.3738
A, B = 0.314, 0.484
def say(m):
    s = "[%s] %s" % (time.strftime("%H:%M:%S"), m); print(s, flush=True)
    with open(LOGF, "a", encoding="utf-8") as fh: fh.write(s + chr(10))
def score(r):
    d = A*r["sel"] + B*r["db"]
    r["dMAE"] = d; r["gain"] = -50.0*d/MT
    return r
if __name__ == "__main__":
    res = []; t0 = time.time()
    say("bolder1 low-w sweep")
    ws = [round(0.42 + 0.02*i, 2) for i in range(13)]      # 0.42 .. 0.66
    as_ = [round(0.10 + 0.05*j, 2) for j in range(15)]     # 0.10 .. 0.80
    ks = (8, 12, 16, 20, 24, 29)
    n = 0
    for w in ws:
        for a in as_:
            for k in ks:
                res.append(score(R.ev(w, a, k, "mean", "robust"))); n += 1
        say("w=%.2f done (%d cfg, %.0fs)" % (w, n, time.time()-t0))
    try:
        old = json.load(open(Z + r"\dense5.json", encoding="utf-8"))
        for r in old:
            res.append(score(r))
        say("merged dense5.json (%d)" % len(old))
    except Exception as e:
        say("dense5 merge failed: %s" % e)
    def ok(r):
        return r["disp"] <= 0.052 and all(int(x) >= 9 for x in r["neg"].split("/"))
    adm = [r for r in res if ok(r)]
    adm.sort(key=lambda r: -r["gain"])
    say("total %d adm %d; top20 by model gain (A=%.3f B=%.3f):" % (len(res), len(adm), A, B))
    for r in adm[:20]:
        say("w%.2f a%.2f k%d %s disp %.4f sel %+.5f db %+.5f | gain %.5f (dMAE %+.5f)" % (
            r["w"], r["a"], r["k"], r["kind"][:4], r["disp"], r["sel"], r["db"], r["gain"], r["dMAE"]))
    json.dump(adm, open(Z + r"\bolder1.json", "w", encoding="utf-8"), ensure_ascii=False)
    say("saved bolder1.json")
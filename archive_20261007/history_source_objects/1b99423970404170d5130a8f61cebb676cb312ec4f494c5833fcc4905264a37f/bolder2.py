"""bolder2: fine (w,a) grid at k=29 around the new model optimum; ranks under several (alpha,beta)
hypotheses (3-receipt fit, 2-receipt fit, and a shrunk variant) + reports maximin choice."""
import sys, json, time
sys.path.insert(0, r"Z:\driver")
import numpy as np
import rank2 as R
Z = r"Z:\research"; MT = 126.3738
HYP = {"fit3": (0.314, 0.484), "fit2": (0.4766, 0.8006), "shrunk": (0.22, 0.36), "shapeonly": (0.314, 0.0)}
def gains(r):
    return {k: -50.0*(a*r["sel"] + b*r["db"])/MT for k, (a, b) in HYP.items()}
if __name__ == "__main__":
    res = []
    for w in [round(0.54+0.01*i, 2) for i in range(13)]:
        for a in [round(0.30+0.025*j, 3) for j in range(13)]:
            r = R.ev(w, a, 29, "mean", "robust")
            if r["disp"] <= 0.050 and all(int(x) >= 9 for x in r["neg"].split("/")):
                g = gains(r); r["g"] = g; r["gmin"] = min(g.values()); r["gfit3"] = g["fit3"]
                res.append(r)
    res.sort(key=lambda r: -r["gmin"])
    print("top15 by maximin across hypotheses:")
    for r in res[:15]:
        print("w%.2f a%.3f disp %.4f sel %+.5f db %+.5f | fit3 %.5f fit2 %.5f shrunk %.5f shapeonly %.5f | min %.5f" % (
            r["w"], r["a"], r["disp"], r["sel"], r["db"], r["g"]["fit3"], r["g"]["fit2"], r["g"]["shrunk"], r["g"]["shapeonly"], r["gmin"]))
    res.sort(key=lambda r: -r["gfit3"])
    print("\ntop8 by fit3:")
    for r in res[:8]:
        print("w%.2f a%.3f disp %.4f sel %+.5f db %+.5f | fit3 %.5f fit2 %.5f shrunk %.5f shapeonly %.5f | min %.5f" % (
            r["w"], r["a"], r["disp"], r["sel"], r["db"], r["g"]["fit3"], r["g"]["fit2"], r["g"]["shrunk"], r["g"]["shapeonly"], r["gmin"]))
    json.dump(res, open(Z + r"\bolder2.json", "w", encoding="utf-8"), ensure_ascii=False)
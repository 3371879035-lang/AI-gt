"""bolder3: greedy complementary member selection inside the verified fold protocol.
Per fold: greedily add the member that most reduces train MAE of (1-a)*Pw + a*mean(sel),
re-optimise a on train, then evaluate on the held-out fold. Compared against uniform k=29."""
import sys, time
sys.path.insert(0, r"Z:\driver")
import numpy as np
import verified_eval as VE
MS, M6, MEM, MDV, PARTS = VE._build()
y = VE.y; SUB = VE.SUB
AG = np.round(np.arange(0.10, 0.75, 0.05), 3)
def greedy_fold(P, tr, va, maxk=12):
    ytr = y[SUB][tr]; ptr = P[tr]
    chosen = []; s = np.zeros(tr.sum()); best = None
    for step in range(maxk):
        cand = None
        for j in range(len(MS)):
            if j in chosen: continue
            agg = (s + MEM[j][tr]) / (len(chosen)+1)
            for a in AG:
                m = np.abs(ytr - (1-a)*ptr - a*agg).mean()
                if cand is None or m < cand[0]: cand = (m, j)
        if cand is None: break
        if best is not None and cand[0] >= best - 1e-7: break
        best = cand[0]; chosen.append(cand[1]); s = s + MEM[cand[1]][tr]
    # re-optimise a on train for the final subset
    aggtr = np.mean([MEM[j][tr] for j in chosen], 0)
    at = min(AG, key=lambda a: np.abs(ytr - (1-a)*ptr - a*aggtr).mean())
    agg = np.mean([MEM[j] for j in chosen], 0)
    pred = (1-at)*P + at*agg
    sel = float((np.abs(y[SUB][va]-pred[va]) - np.abs(y[SUB][va]-P[va])).mean())
    lvl = float(abs((pred[va]-P[va]).mean()))
    return sel, lvl, chosen, at
def run(w, kind):
    P = w*MDV + (1-w)*M6; b = {1: [], 2: [], 3: []}; d = {1: [], 2: [], 3: []}
    for bucket, va, tr in PARTS:
        if kind == "greedy":
            sel, lvl, ch, at = greedy_fold(P, tr, va)
        else:
            agg = MEM.mean(0); pred = (1-0.45)*P + 0.45*agg
            pred = pred - float(np.mean(pred[tr]-P[tr]))
            sel = float((np.abs(y[SUB][va]-pred[va]) - np.abs(y[SUB][va]-P[va])).mean()); lvl = abs(float((pred[va]-P[va]).mean())); ch = []; at = 0.45
        b[bucket].append(sel); d[bucket].append(lvl)
    o = {"w": w, "kind": kind, "sel": float(np.mean(b[1])), "conf": float(np.mean(b[2])), "test": float(np.mean(b[3])),
         "disp": float(np.max(d[1]+d[2]+d[3])), "neg": "%d/%d/%d" % (sum(1 for x in b[1] if x < 0), sum(1 for x in b[2] if x < 0), sum(1 for x in b[3] if x < 0))}
    P05 = 0.5*MDV + 0.5*M6
    db = float(np.mean([(np.abs(y[SUB][va]-P[va]) - np.abs(y[SUB][va]-P05[va])).mean() for _, va, tr in PARTS[:10]]))
    o["db"] = db
    o["gain_fit3"] = -50.0*(0.314*o["sel"] + 0.484*db)/126.3738
    o["gain_fit2"] = -50.0*(0.4766*o["sel"] + 0.8006*db)/126.3738
    o["gain_shape"] = -50.0*(0.314*o["sel"])/126.3738
    return o
if __name__ == "__main__":
    for w in (0.55, 0.58, 0.60):
        t0 = time.time(); r = run(w, "greedy")
        print("GREEDY w%.2f sel %+.5f conf %+.5f test %+.5f db %+.5f disp %.4f neg %s | fit3 %+.5f fit2 %+.5f shape %+.5f (%.0fs)" % (
            r["w"], r["sel"], r["conf"], r["test"], r["db"], r["disp"], r["neg"], r["gain_fit3"], r["gain_fit2"], r["gain_shape"], time.time()-t0), flush=True)
    for w in (0.58,):
        t0 = time.time(); r = run(w, "uniform")
        print("UNIFORM w%.2f a0.45 sel %+.5f db %+.5f disp %.4f neg %s | fit3 %+.5f fit2 %+.5f shape %+.5f (%.0fs)" % (
            r["w"], r["sel"], r["db"], r["disp"], r["neg"], r["gain_fit3"], r["gain_fit2"], r["gain_shape"], time.time()-t0), flush=True)
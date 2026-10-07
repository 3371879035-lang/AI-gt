import sys, time
sys.path.insert(0, r"Z:\driver")
import numpy as np
from scipy.optimize import minimize
import loop5 as L
def fit_slsqp(A, b, x0=None):
    n = A.shape[1]
    if x0 is None: x0 = np.full(n, 1.0/n)
    f = lambda x: np.abs(A @ x - b).mean()
    res = minimize(f, x0, method="SLSQP", bounds=[(0.0, 1.0)]*n,
                   constraints=({"type": "eq", "fun": lambda x: x.sum()-1.0},),
                   options={"maxiter": 80, "ftol": 1e-10})
    return res.x
def ev_fit(w, a, fitter):
    P = w*L.MDV + (1-w)*L.M6
    b = {1: [], 2: [], 3: []}; disp = 0.0; betas = []
    for bucket, va, tr in L.PARTS:
        A = L.MEM[:, tr].T
        beta = fitter(A, L.y[L.SUB][tr])
        agg = beta @ L.MEM
        pred = (1-a)*P + a*agg
        pred = pred - float(np.mean(pred[tr]-P[tr]))
        disp = max(disp, abs(float(np.mean(pred[va]-P[va]))))
        b[bucket].append(float((np.abs(L.y[L.SUB][va]-pred[va]) - np.abs(L.y[L.SUB][va]-P[va])).mean()))
        betas.append(beta)
    o = {"w": w, "a": a, "disp": disp, "sel": float(np.mean(b[1])), "conf": float(np.mean(b[2])), "test": float(np.mean(b[3]))}
    o["neg"] = "%d/%d/%d" % (sum(1 for x in b[1] if x < 0), sum(1 for x in b[2] if x < 0), sum(1 for x in b[3] if x < 0))
    B = np.stack(betas); o["beta_max"] = float(B.max(1).mean()); o["beta_top5"] = float(np.sort(B, 1)[:, -5:].sum(1).mean())
    P05 = 0.5*L.MDV + 0.5*L.M6
    dbs = [float((np.abs(L.y[L.SUB][va]-P[va]) - np.abs(L.y[L.SUB][va]-P05[va])).mean()) for _, va, tr in L.PARTS]
    o["db"] = float(np.mean(dbs[:10])); o["total"] = o["sel"]+o["db"]
    o["gainA"] = 0.0464*(-o["sel"]); o["gainB"] = 0.3957*(0.00341/0.01681)*(-o["total"])
    return o
if __name__ == "__main__":
    t0 = time.time()
    r = ev_fit(0.70, 0.40, fit_slsqp)
    print("SLSQP fit w0.70 a0.40: sel %+.5f conf %+.5f test %+.5f disp %.4f neg %s beta_max %.3f top5 %.3f gain %.5f (%.0fs)" % (
        r["sel"], r["conf"], r["test"], r["disp"], r["neg"], r["beta_max"], r["beta_top5"], min(r["gainA"], r["gainB"]), time.time()-t0))
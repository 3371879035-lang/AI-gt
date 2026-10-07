"""loop5: NEW LINE - simplex-weighted member stacking (IRLS/L1) inside the verified fold protocol.
Instead of 'top-k uniform mean', fit non-negative sum-to-1 weights over the 29 pool members on each
training fold (multiplicative updates for the L1 objective), then blend with the base mixture:
    pred = (1-a)*Pw + a*(sum_j beta_j M_j),  level-neutralised on the train fold.
Ticket is built ONLY if it beats the uniform-top-k frontier (min(A,B) + 3e-4) with disp<=0.050 and
|sel| in the transferable range <=0.06. Runs until 10-02 10:00."""
import sys, json, time, hashlib, zipfile
from pathlib import Path
sys.path.insert(0, r"Z:\driver")
import numpy as np
import verified_eval as VE
Z = Path("Z:/"); LOGF = Z/"logs"/"loop5.out.txt"; LEDGER = Z/"research"/"loop5_ledger.jsonl"
INBOX = Z/"INBOX_FOR_ASSISTANT.md"
ETA = 0.00341/0.01681
DEADLINE = time.mktime(time.strptime("2026-10-02 10:00:00", "%Y-%m-%d %H:%M:%S"))
def say(m):
    s = "[%s] %s" % (time.strftime("%m-%d %H:%M"), m); print(s, flush=True)
    with LOGF.open("a", encoding="utf-8") as fh: fh.write(s + chr(10))
MS, M6, MEM, MDV, PARTS = VE._build()
y = VE.y; SUB = VE.SUB
def fit_simplex(A, b, iters=60):
    n = A.shape[1]; beta = np.full(n, 1.0/n)
    for _ in range(iters):
        r = A @ beta - b
        om = 1.0/np.maximum(np.abs(r), 1e-3)
        g = A.T @ (om * b); h = A.T @ (om * (A @ beta))
        beta = beta * (g/np.maximum(h, 1e-12))
        beta = np.maximum(beta, 1e-9); beta = beta/beta.sum()
    return beta
def ev_fit(w, a, kind="fit"):
    P = w*MDV + (1-w)*M6
    b = {1: [], 2: [], 3: []}; disp = 0.0
    for bucket, va, tr in PARTS:
        beta = fit_simplex(MEM[:, tr].T, y[SUB][tr]) if kind == "fit" else np.full(len(MS), 1.0/len(MS)); agg = beta @ MEM
        pred = (1-a)*P + a*agg
        pred = pred - float(np.mean(pred[tr]-P[tr]))
        disp = max(disp, abs(float(np.mean(pred[va]-P[va]))))
        b[bucket].append(float((np.abs(y[SUB][va]-pred[va]) - np.abs(y[SUB][va]-P[va])).mean()))
    o = {"kind": kind, "w": w, "a": a, "disp": disp, "sel": float(np.mean(b[1])), "conf": float(np.mean(b[2])), "test": float(np.mean(b[3]))}
    o["neg"] = "%d/%d/%d" % (sum(1 for x in b[1] if x < 0), sum(1 for x in b[2] if x < 0), sum(1 for x in b[3] if x < 0))
    P05 = 0.5*MDV+0.5*M6
    db = []
    for bucket, va, tr in PARTS:
        db.append(float((np.abs(y[SUB][va]-P[va]) - np.abs(y[SUB][va]-P05[va])).mean()))
    o["db"] = float(np.mean(db[:10])); o["total"] = o["sel"]+o["db"]
    o["gainA"] = 0.0464*(-o["sel"]); o["gainB"] = 0.3957*ETA*(-o["total"]); o["gain"] = min(o["gainA"], o["gainB"])
    return o
if __name__ == "__main__":
    say("loop5 start (simplex IRLS member stacking; frontier gain=0.00154)")
    best = {"gain": 0.00154}; built = 0; rnd = 0
    while time.time() < DEADLINE:
        rnd += 1
        w = round(float(np.random.RandomState(1000+rnd).uniform(0.62, 0.80)), 2)
        a = round(float(np.random.RandomState(2000+rnd).uniform(0.25, 0.55)), 2)
        r = ev_fit(w, a); r["rnd"] = rnd
        with LEDGER.open("a", encoding="utf-8") as fh: fh.write(json.dumps(r) + chr(10))
        hit = ""
        ok = (r["disp"] <= 0.050 and all(int(x) >= 9 for x in r["neg"].split("/")) and abs(r["sel"]) <= 0.06
              and r["gain"] > best["gain"] + 3e-4)
        if ok and built < 6:
            best = r
            hit = " | FRONTIER (not yet ticketable automatically - needs deployment fit)"
        say("r%d w%.2f a%.2f disp %.4f sel %+.5f db %+.5f tot %+.5f gainA %.5f gainB %.5f gain %.5f neg %s%s" % (
            rnd, r["w"], r["a"], r["disp"], r["sel"], r["db"], r["total"], r["gainA"], r["gainB"], r["gain"], r["neg"], hit))
        if rnd % 5 == 0:
            with INBOX.open("a", encoding="utf-8") as fh:
                fh.write("[%s] LOOP5 (simplex-fit line) r%d best gain %.5f w%.2f a%.2f sel %+.5f disp %.4f\n" % (
                    time.strftime("%m-%d %H:%M"), rnd, best["gain"], best.get("w", -9), best.get("a", -9), best.get("sel", 0), best.get("disp", 0)))
        time.sleep(30)
    say("loop5 done")
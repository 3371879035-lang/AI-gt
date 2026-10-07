"""Iron line: V17-style bagged kernel correction on a strong Iron baseline, 15-partition protocol.
Select on seeds 1-2 (10 partitions), confirm on seed 3 (5). Gate: >=8/10 + 5/5."""
import os, sys, json, math, time, csv
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k] = "1"
from pathlib import Path
import numpy as np
Z = Path("Z:/"); REPO = Z/"repro_repo"; ROOT = Z/"research"/"overnight_rs"; ROOT.mkdir(parents=True, exist_ok=True)
LOG = Z/"logs"/"iron_rs.out.txt"
def say(m):
    s = "[%s] %s" % (time.strftime("%H:%M:%S"), m); print(s, flush=True)
    with LOG.open("a", encoding="utf-8") as fh: fh.write(s+"\n")
with (REPO/"work/v20y_final_20260926/data/train_samples.csv").open(encoding="utf-8-sig", newline="") as fh:
    Y = np.array([[float(r["tap_iron"]), float(r["tap_time_len"])] for r in csv.DictReader(fh)])
X = np.genfromtxt(REPO/"work/v20y_final_20260926/data/train_features.csv", delimiter=",", dtype=float, skip_header=1)[:, 1:]
n = len(Y)
folds = {}
for f, src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
               ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
               ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    folds[f] = json.loads((REPO/src).read_text(encoding="utf-8"))["fold"]
cover = np.zeros(n, bool)
for f in folds: cover[np.asarray(folds[f]["valid"])] = True
SUB = np.where(cover)[0]
# strong baseline: V20Y pipeline if it accepts a DataFrame, else HGB fallback
def pipeline_predict(df):
    import sys as _s, joblib
    _s.path.insert(0, str(REPO/"work/v20y_final_20260926"))
    import v20y_model  # noqa: F401
    pipe = joblib.load(REPO/"work/v20y_final_20260926/models/pipeline.joblib")
    pr = pipe.predict(df)
    return np.asarray(pr)

def baseline_fit(Xtr, ytr, Xva):
    from sklearn.ensemble import HistGradientBoostingRegressor
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, random_state=7)
    m.fit(Xtr, np.log(ytr))
    return np.exp(m.predict(Xva)), "hgb"
def rbf(A, B, sig2):
    d2 = ((A[:, None, :]-B[None, :, :])**2).sum(-1)
    return np.exp(-d2/(2.0*sig2))
BASE_ALL = None
try:
    import pandas as pd, joblib, sys as _sys
    _sys.path.insert(0, str(REPO/"work/v20y_final_20260926"))
    import v20y_model  # noqa: F401
    _df = pd.read_csv(REPO/"work/v20y_final_20260926/data/train_features.csv", encoding="utf-8-sig")
    _sm = pd.read_csv(REPO/"work/v20y_final_20260926/data/train_samples.csv", encoding="utf-8-sig")
    _df = _df.merge(_sm[["sample_id", "spout_no"]], on="sample_id", how="left")
    _pipe = joblib.load(REPO/"work/v20y_final_20260926/models/pipeline.joblib")
    _pr = np.asarray(_pipe.predict(_df))
    _truth = np.array([float(r["tap_iron"]) for r in _sm.to_dict("records")])
    if _pr.ndim == 2 and _pr.shape[1] == 2:
        _m0 = float(np.mean(np.abs(_pr[:, 0]-_truth))); _m1 = float(np.mean(np.abs(_pr[:, 1]-_truth)))
        _col = 0 if _m0 <= _m1 else 1
        BASE_ALL = _pr[:, _col].ravel()
        print("BASELINE = V20Y pipeline; iron column %d, MAE %.3f (other col %.3f)" % (_col, min(_m0, _m1), max(_m0, _m1)), flush=True)
    else:
        BASE_ALL = _pr.ravel()
        print("BASELINE = V20Y pipeline single column, shape", BASE_ALL.shape, flush=True)
except Exception as _e:
    print("pipeline unavailable, falling back to HGB:", str(_e)[:160], flush=True)
say("IRON start: bagged RBF-kernel correction on log-residual vs strong baseline; 12x80%%; gate 8/10+5/5")
recs = []
for w in (0.3, 0.5, 0.7):
    sel, conf = [], []
    for seed in (1, 2, 3):
        order = SUB[np.random.RandomState(seed).permutation(len(SUB))]
        for k in range(5):
            va = order[k::5]; tr = np.setdiff1d(SUB, va)
            mu, sd = X[tr].mean(0), X[tr].std(0)+1e-9
            Atr, Ava = (X[tr]-mu)/sd, (X[va]-mu)/sd
            y = Y[:, 0]
            base_va, kind = (BASE_ALL[va], 'v20y_pipeline') if BASE_ALL is not None else baseline_fit(X[tr], y[tr], X[va])
            sub = Atr[np.random.RandomState(seed).choice(len(tr), min(400, len(tr)), replace=False)]
            d2 = ((sub[:, None, :]-sub[None, :, :])**2).sum(-1); sig2 = float(np.median(d2[d2 > 0]))+1e-9
            rng = np.random.RandomState(5000+seed); res = np.log(y[tr])-np.log(base_va if False else np.exp(np.log(y[tr])*0+np.log(y[tr])))
            # residual target: log y - log baseline on TRAIN rows (baseline predicted in-sample via same fold fit)
            base_tr = BASE_ALL[tr] if BASE_ALL is not None else baseline_fit(X[tr], y[tr], X[tr])[0]
            res = np.log(y[tr])-np.log(base_tr)
            preds = []
            for b in range(12):
                selr = rng.choice(len(tr), int(0.8*len(tr)), replace=True)
                K = rbf(Atr[selr], Atr[selr], sig2)
                alpha = np.linalg.solve(K + 1.0*np.eye(len(selr)), res[selr])
                preds.append(rbf(Atr[selr], Ava, sig2).T @ alpha)
            I = base_va*np.exp(w*np.mean(preds, axis=0))
            wm = np.abs(y[va]-I).sum()/y[va].sum(); wb = np.abs(y[va]-base_va).sum()/y[va].sum()
            (sel if seed < 3 else conf).append(float(wm-wb))
    rec = {"arm": "bagged_rbf_w%.1f" % w, "sel_mean": float(np.mean(sel)), "sel_neg": int(sum(1 for x in sel if x < 0)),
           "conf_mean": float(np.mean(conf)), "conf_neg": int(sum(1 for x in conf if x < 0)), "baseline": kind}
    rec["level"] = float(level)
    rec["gate"] = bool(rec["sel_neg"] >= 8 and rec["conf_neg"] == 5 and abs(float(level)) < 0.01 and rec.get("baseline") == "v20y_pipeline")
    recs.append(rec)
    say("w=%.1f sel %d/10 (%+.6f) conf %d/5 (%+.6f) gate=%s baseline=%s" % (w, rec["sel_neg"], rec["sel_mean"], rec["conf_neg"], rec["conf_mean"], rec["gate"], rec["baseline"]))
with (ROOT/"iron_ledger.jsonl").open("a", encoding="utf-8") as fh:
    for r in recs: fh.write(json.dumps(r, ensure_ascii=False)+"\n")
say("IRON done")


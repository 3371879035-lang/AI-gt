"""Next family (historically motivated): CROSS-TARGET Iron model -- Iron predicted with the parent Time as input.
V16's cross-target propagation produced the single biggest official jump (+0.0187). Here it is a BASE model
(not a correction) and it is scored against the TRUE Iron parent (V20Y pipeline) on 15 partitions."""
import sys, json, time, csv
sys.path.insert(0, r"Z:\driver")
from _common import *
Z = Path("Z:/"); ROOT = Z/"research"/"overnight_rs"; ROOT.mkdir(parents=True, exist_ok=True)
LOGF = Z/"logs"/"cross_target.out.txt"
def say(m):
    s = "[%s] %s" % (time.strftime("%H:%M:%S"), m); print(s, flush=True)
    with LOGF.open("a", encoding="utf-8") as fh: fh.write(s+"\n")
X, names, Y, parent_t, cover, folds, n = load_all()
import pandas as pd, joblib
sys.path.insert(0, str(REPO/"work/v20y_final_20260926"))
import v20y_model  # noqa
df = pd.read_csv(REPO/"work/v20y_final_20260926/data/train_features.csv", encoding="utf-8-sig")
sm = pd.read_csv(REPO/"work/v20y_final_20260926/data/train_samples.csv", encoding="utf-8-sig")
df = df.merge(sm[["sample_id", "spout_no"]], on="sample_id", how="left")
pr = np.asarray(joblib.load(REPO/"work/v20y_final_20260926/models/pipeline.joblib").predict(df))
truth = np.array([float(r["tap_iron"]) for r in sm.to_dict("records")])
col = 0 if np.mean(np.abs(pr[:, 0]-truth)) <= np.mean(np.abs(pr[:, 1]-truth)) else 1
BASE = pr[:, col]
say("true Iron parent loaded (MAE %.3f); cross-target arm = features + parent Time" % float(np.mean(np.abs(BASE-truth))))
mask = np.isfinite(parent_t)
SUB = np.where(mask)[0]
from sklearn.ensemble import HistGradientBoostingRegressor
sel, conf = [], []
for seed in (1, 2, 3):
    order = SUB[np.random.RandomState(seed).permutation(len(SUB))]
    for k in range(5):
        va = order[k::5]; tr = np.setdiff1d(SUB, va)
        Atr = np.column_stack([X[tr], parent_t[tr]]); Ava = np.column_stack([X[va], parent_t[va]])
        m = HistGradientBoostingRegressor(loss="absolute_error", max_iter=250, learning_rate=0.06, random_state=7)
        m.fit(Atr, Y[tr, 0]); P = m.predict(Ava)
        wm = np.abs(Y[va, 0]-P).sum()/Y[va, 0].sum(); wb = np.abs(Y[va, 0]-BASE[va]).sum()/Y[va, 0].sum()
        (sel if seed < 3 else conf).append(float(wm-wb))
rec = {"arm": "cross_target_iron_hgb", "sel_mean": float(np.mean(sel)), "sel_neg": int(sum(1 for x in sel if x < 0)),
       "conf_mean": float(np.mean(conf)), "conf_neg": int(sum(1 for x in conf if x < 0))}
rec["gate"] = bool(rec["sel_neg"] >= 8 and rec["conf_neg"] == 5)
say("cross-target Iron: sel %d/10 (%+.6f) conf %d/5 (%+.6f) gate=%s" % (rec["sel_neg"], rec["sel_mean"], rec["conf_neg"], rec["conf_mean"], rec["gate"]))
with (ROOT/"cross_target_ledger.jsonl").open("a", encoding="utf-8") as fh: fh.write(json.dumps(rec)+"\n")
say("CROSS-TARGET done")

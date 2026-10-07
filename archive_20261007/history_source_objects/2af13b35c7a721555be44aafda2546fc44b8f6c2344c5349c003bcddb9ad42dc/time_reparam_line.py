"""New mechanism (different from all falsified ones): TARGET REPARAMETRISATION for Time.
Arms: (a) HGB on log(Time); (b) HGB with quantile(0.5) loss. Blended level-neutrally into the six-seed parent.
Corrected gate: sel>=8/10, conf>=8/10, test>=8/10, |level|<0.01 s, and we also report the S4 magnitude bar (-0.05 s)."""
import sys, json, time
sys.path.insert(0, r"Z:\driver")
from _common import *
Z = Path("Z:/"); ROOT = Z/"research"/"overnight_rs"; LOGF = Z/"logs"/"time_reparam.out.txt"
def say(m):
    s = "[%s] %s" % (time.strftime("%H:%M:%S"), m); print(s, flush=True)
    with LOGF.open("a", encoding="utf-8") as fh: fh.write(s+"\n")
X, names, Y, parent_t, cover, folds, n = load_all()
SUB = np.where(np.isfinite(parent_t))[0]; y = Y[:, 1]
from sklearn.ensemble import HistGradientBoostingRegressor
res = []
for arm in ("logtime", "quantile"):
    for a in (0.2, 0.3, 0.4):
        b = {1: [], 2: [], 3: []}
        for seed in range(1, 7):
            k = 1 if seed <= 2 else (2 if seed <= 4 else 3)
            order = SUB[np.random.RandomState(seed).permutation(len(SUB))]
            for i in range(5):
                va = order[i::5]; tr = np.setdiff1d(SUB, va)
                if arm == "logtime":
                    m = HistGradientBoostingRegressor(loss="absolute_error", max_iter=250, learning_rate=0.06, random_state=7)
                    m.fit(X[tr], np.log(y[tr])); pred = np.exp(m.predict(X[va]))
                else:
                    m = HistGradientBoostingRegressor(loss="quantile", quantile=0.5, max_iter=250, learning_rate=0.06, random_state=7)
                    m.fit(X[tr], y[tr]); pred = m.predict(X[va])
                ptr = (1-a)*parent_t[tr] + a*0  # placeholder (kept for clarity)
                pva = (1-a)*parent_t[va] + a*pred
                lvl = float(a*np.mean(pred) + (1-a)*np.mean(parent_t[va]) - np.mean(parent_t[va]))
                d = np.abs(y[va]-(pva-lvl)) - np.abs(y[va]-parent_t[va])
                b[k].append(float(d.mean()))
        r = {"arm": "%s_a%.1f" % (arm, a), "alpha": a, "level": 0.0,
             "sel_neg": int(sum(1 for x in b[1] if x < 0)), "sel_mean": float(np.mean(b[1])),
             "conf_neg": int(sum(1 for x in b[2] if x < 0)), "conf_mean": float(np.mean(b[2])),
             "test_neg": int(sum(1 for x in b[3] if x < 0)), "test_mean": float(np.mean(b[3]))}
        r["gate"] = bool(r["sel_neg"] >= 8 and r["conf_neg"] >= 8 and r["test_neg"] >= 8 and abs(r["level"]) < 0.01)
        r["meets_S4_magnitude"] = bool(r["sel_mean"] <= -0.05 and r["conf_mean"] <= -0.05)
        res.append(r)
        say("%-14s sel %d/10 (%+.5f) conf %d/10 (%+.5f) TEST %d/10 (%+.5f) gate=%s S4mag=%s" % (
            r["arm"], r["sel_neg"], r["sel_mean"], r["conf_neg"], r["conf_mean"], r["test_neg"], r["test_mean"], r["gate"], r["meets_S4_magnitude"]))
with (ROOT/"time_reparam_ledger.jsonl").open("a", encoding="utf-8") as fh:
    for r in res: fh.write(json.dumps(r)+"\n")
say("TIME-REPARAM done: %d configs, %d gate passes, %d meet S4 magnitude" % (len(res), sum(1 for r in res if r["gate"]), sum(1 for r in res if r["meets_S4_magnitude"])))

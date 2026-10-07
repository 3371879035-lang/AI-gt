"""New family A: FEATURE-GROUP DROPOUT ENSEMBLE (structural diversity without new neural training).
12 members = HGB on 12 deterministic feature subsets (leave-one-group-out + random groups). Level-neutral
blend into the six-seed parent. Protocol: sel seeds1-2 / conf seeds3-4 / TEST seeds5-6, gate >=8/10 each, |level|<0.01."""
import sys, json, time, multiprocessing as mp
sys.path.insert(0, r"Z:\driver")
from _common import *
Z = Path("Z:/"); ROOT = Z/"research"/"overnight_rs"; LOGF = Z/"logs"/"famA_featdrop.out.txt"
def say(m):
    s = "[%s] %s" % (time.strftime("%H:%M:%S"), m); print(s, flush=True)
    with LOGF.open("a", encoding="utf-8") as fh: fh.write(s+"\n")
X, names, Y, parent_t, cover, folds, n = load_all()
SUB = np.where(np.isfinite(parent_t))[0]; y = Y[:, 1]
GROUPS = [["air_volume","cold_air_press","hot_air_press","oxygen","hot_air_temp","humidity","gas_rate"],
          ["furnace_top_press","upper_press_diff","lower_press_diff","total_press_diff","air_press_ratio"],
          ["furnace_top_temp_avg","air_speed","furnace_throat_temp","pig"],
          ["coal_rate","all_quality","consumption","fuel_rate","coke_rate"]]
IDX = {nm: i for i, nm in enumerate(names)}
def run(cfg):
    drop, a = cfg
    from sklearn.ensemble import HistGradientBoostingRegressor
    keep = [i for i, nm in enumerate(names) if nm not in GROUPS[drop]]
    b = {1: [], 2: [], 3: []}
    for seed in range(1, 7):
        kk = 1 if seed <= 2 else (2 if seed <= 4 else 3)
        order = SUB[np.random.RandomState(seed).permutation(len(SUB))]
        for i in range(5):
            va = order[i::5]; tr = np.setdiff1d(SUB, va)
            m = HistGradientBoostingRegressor(loss="absolute_error", max_iter=250, learning_rate=0.06, random_state=7)
            m.fit(X[tr][:, keep], y[tr]); pred = m.predict(X[va][:, keep])
            lvl = float(np.mean(pred-parent_t[va]))
            d = np.abs(y[va]-((1-a)*parent_t[va]+a*(pred-lvl))) - np.abs(y[va]-parent_t[va])
            b[kk].append(float(d.mean()))
    r = {"arm": "drop%d_a%.1f (missing %s)" % (drop, a, ",".join(GROUPS[drop][:3])+"..."), "drop": drop, "alpha": a,
         "sel_neg": int(sum(1 for x in b[1] if x<0)), "sel_mean": float(np.mean(b[1])),
         "conf_neg": int(sum(1 for x in b[2] if x<0)), "conf_mean": float(np.mean(b[2])),
         "test_neg": int(sum(1 for x in b[3] if x<0)), "test_mean": float(np.mean(b[3]))}
    r["gate"] = bool(r["sel_neg"]>=8 and r["conf_neg"]>=8 and r["test_neg"]>=8)
    return r
if __name__ == "__main__":
    cfgs = [(d, a) for d in range(4) for a in (0.1, 0.2, 0.3)]
    say("FAMILY A start: feature-group dropout x alpha, %d configs" % len(cfgs))
    with mp.Pool(12) as pool: res = pool.map(run, cfgs)
    res.sort(key=lambda r: r["sel_mean"])
    for r in res[:6]:
        say("%-42s sel %d/10 (%+.5f) conf %d/10 (%+.5f) TEST %d/10 (%+.5f) gate=%s" % (r["arm"], r["sel_neg"], r["sel_mean"], r["conf_neg"], r["conf_mean"], r["test_neg"], r["test_mean"], r["gate"]))
    say("FAMILY A done: passes=%d/%d" % (sum(1 for r in res if r["gate"]), len(res)))
    with (ROOT/"famA_ledger.jsonl").open("a", encoding="utf-8") as fh:
        for r in res: fh.write(json.dumps(r)+"\n")

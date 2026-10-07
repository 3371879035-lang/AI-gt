import numpy as np, sys, csv, json, time, traceback
sys.path.insert(0, r"Z:\driver")
from _common import load_all, REPO
from pathlib import Path
import lightgbm as lgb
from catboost import CatBoostRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
Z = Path("Z:/"); R = Z/"repro_repo"
X, names, Y, parent_t, cover, folds, n = load_all()
rows = list(csv.DictReader(open(REPO/"work/v20y_final_20260926/data/train_samples.csv", encoding="utf-8-sig")))
sp = np.array([int(r["spout_no"]) for r in rows], float).reshape(-1, 1)
F = np.hstack([X, sp]); names2 = list(names)+["spout_no"]
def parent_pred(f):
    if f == "dev2":
        p = np.load(R/"work/structural_dream_20260927_r11_logsmooth/runs/dev2/champion_development_reference.npz")["pred"]
        if p.shape[0] == len(folds[f]["valid"]): return p
        print("!! dev2 ref shape mismatch", p.shape, len(folds[f]["valid"]))
    return np.load(R/("work/agent_dream_20260927_v4/evidence/r19b/%s/MATCHED.npz" % f))["baseline"]
def fit_all(Ftr, ytr):
    M = {}
    try:
        M["lgb_l1"] = lgb.LGBMRegressor(objective="regression_l1", n_estimators=700, learning_rate=0.03,
            num_leaves=31, min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            n_jobs=4, random_state=7, verbose=-1).fit(Ftr, ytr)
    except Exception as e: print("lgb fail", e)
    try:
        M["hgb_l1"] = HistGradientBoostingRegressor(loss="absolute_error", max_iter=500, learning_rate=0.05,
            max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, random_state=7).fit(Ftr, ytr)
    except Exception as e: print("hgb fail", e)
    try:
        M["cat_mae"] = CatBoostRegressor(loss_function="MAE", iterations=800, learning_rate=0.05, depth=6,
            l2_leaf_reg=3.0, verbose=0, thread_count=4, random_seed=7, allow_writing_files=False).fit(Ftr, ytr)
    except Exception as e: print("cat fail", e)
    try:
        M["et_l1"] = ExtraTreesRegressor(n_estimators=300, criterion="absolute_error", min_samples_leaf=5,
            n_jobs=4, random_state=7).fit(Ftr, ytr)
    except Exception as e: print("et fail", e)
    try:
        M["knn25"] = KNeighborsRegressor(n_neighbors=25, weights="distance", n_jobs=4).fit(Ftr, ytr)
    except Exception as e: print("knn fail", e)
    return M
res = {}
for f in ("dev0", "dev1", "dev2"):
    t0 = time.time()
    tr = np.asarray(folds[f]["train"]); va = np.asarray(folds[f]["valid"])
    Ftr, Fva = F[tr], F[va]; ytr, yva = Y[tr, 0], Y[va, 0]
    par = parent_pred(f)[:, 0]
    base_mae = float(np.abs(par - yva).mean())
    print("\n=== %s n_train=%d n_valid=%d time=%.0fs" % (f, len(tr), len(va), time.time()-t0), flush=True)
    print("parent iron MAE %.4f  WMAPE %.6f  bias %+0.3f  median_resid %+0.3f" % (
        base_mae, np.abs(par-yva).sum()/np.abs(yva).sum(), (par-yva).mean(), np.median(par-yva)), flush=True)
    const = np.full(len(va), np.median(ytr))
    print("const-median(tr) MAE %.4f" % np.abs(const-yva).mean(), flush=True)
    M = fit_all(Ftr, ytr)
    res[f] = {"parent": base_mae, "const": float(np.abs(const-yva).mean())}
    for k, m in M.items():
        p = m.predict(Fva)
        mae = float(np.abs(p - yva).mean())
        corr = float(np.corrcoef(p - yva, par - yva)[0, 1])
        line = "  %-8s MAE %8.4f (%+7.4f vs parent) corr %+0.4f" % (k, mae, mae-base_mae, corr)
        for w in (0.7, 0.5, 0.3):
            wm = float(np.abs(w*par + (1-w)*p - yva).mean())
            line += " | w%.1f %8.4f%+7.4f" % (w, wm, wm-base_mae)
        med = float(np.abs(np.median(np.stack([par, p]), 0) - yva).mean())
        line += " | med %8.4f%+7.4f" % (med, med-base_mae)
        print(line, flush=True)
        res[f][k] = {"mae": mae, "corr": corr, "w0.7": float(np.abs(0.7*par+0.3*p-yva).mean()),
                     "w0.5": float(np.abs(0.5*par+0.5*p-yva).mean()), "w0.3": float(np.abs(0.3*par+0.7*p-yva).mean()), "med": med}
    res[f]["parent_median_resid"] = float(np.median(par - yva))
    res[f]["parent_mean_resid"] = float((par - yva).mean())
    print("  elapsed %.0fs" % (time.time()-t0), flush=True)
# cross-fold level shift test
print("\n=== cross-fold parent level-shift test (median residual from fold i applied to fold j) ===", flush=True)
P = {}
for f in ("dev0","dev1","dev2"):
    va = np.asarray(folds[f]["valid"]); P[f] = (parent_pred(f)[:,0], Y[va,0])
for i in P:
    pi, yi = P[i]; m = np.median(pi-yi); mu = (pi-yi).mean()
    for j in P:
        pj, yj = P[j]
        print("  shift_from_%s (median %+0.3f mean %+0.3f) -> %s: base %.4f  after_med_shift %.4f (%+0.4f)  after_mean_shift %.4f (%+0.4f)" % (
            i, m, mu, j, np.abs(pj-yj).mean(), np.abs(pj-m-yj).mean(), np.abs(pj-m-yj).mean()-np.abs(pj-yj).mean(),
            np.abs(pj-mu-yj).mean(), np.abs(pj-mu-yj).mean()-np.abs(pj-yj).mean()), flush=True)
json.dump(res, open(r"Z:\logs\iron_bakeoff.json","w"), indent=1, ensure_ascii=False)
print("\nDONE", flush=True)
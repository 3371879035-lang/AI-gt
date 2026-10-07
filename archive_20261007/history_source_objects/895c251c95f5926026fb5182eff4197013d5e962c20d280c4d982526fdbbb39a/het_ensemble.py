"""het_ensemble: heterogeneous ensemble evaluated in the SAME fold protocol (out-of-sample).
Models per fold: CatBoost(MAE), LightGBM(L1), XGBoost(absoluteerror), HistGB(absolute), ExtraTrees,
RandomForest, Ridge+Spline, KNN. Plus the existing retrained NN mean (NEWM6, 17 seeds).
Saves OOF predictions for blending; prints per-model MAE and simple blend MAEs."""
import os, sys, json, time
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import numpy as np, pandas as pd
from pathlib import Path
Z = Path("Z:/")
sys.path.insert(0, r"Z:\driver")
import newbase_eval as NE
DATA = Z/"repro_repo"/"work/v20y_final_20260926"/"data"
# ---- features ----
samples = pd.read_csv(DATA/"train_samples.csv"); feats = pd.read_csv(DATA/"train_features.csv")
df = samples.merge(feats, on="sample_id", how="left", sort=False, validate="one_to_one")
RAW = ['air_volume','cold_air_press','hot_air_press','oxygen','hot_air_temp','coal_rate','humidity','gas_rate',
       'furnace_top_press','upper_press_diff','lower_press_diff','total_press_diff','air_press_ratio',
       'furnace_top_temp_avg','air_speed','furnace_throat_temp','pig','all_quality','consumption','fuel_rate',
       'coke_rate','spout_no']
eps = 1e-6
X = df[RAW].to_numpy(float)
eng = np.column_stack([
    X[:, 9] - X[:, 10],
    X[:, 10]/(np.abs(X[:, 11])+eps), X[:, 9]/(np.abs(X[:, 11])+eps),
    X[:, 19]/(np.abs(X[:, 17])+eps), X[:, 20]/(np.abs(X[:, 17])+eps),
    X[:, 5]/(np.abs(X[:, 20])+eps), X[:, 19]/(np.abs(X[:, 20])+eps),
    X[:, 0]/(np.abs(X[:, 3])+eps), X[:, 4]-X[:, 15],
    np.log1p(np.abs(X[:, 0])), np.log1p(np.abs(X[:, 5])), np.log1p(np.abs(X[:, 17])),
])
Xf = np.column_stack([X, eng])
y = df["tap_time_len"].to_numpy(float)
FL = ("dev0","dev1","dev2"); FOLDS = {}
for f, src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
               ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
               ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    FOLDS[f] = np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
SUB = NE.SUB; YSUB = y[SUB]
def models():
    from catboost import CatBoostRegressor
    import lightgbm as lgb, xgboost as xgb
    from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor, RandomForestRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler, SplineTransformer
    from sklearn.linear_model import Ridge
    from sklearn.neighbors import KNeighborsRegressor
    return {
      "cat": lambda: CatBoostRegressor(iterations=2000, depth=6, learning_rate=0.03, l2_leaf_reg=10,
                                       loss_function="MAE", random_seed=7001, thread_count=1, verbose=False, allow_writing_files=False),
      "lgb": lambda: lgb.LGBMRegressor(objective="l1", n_estimators=1500, learning_rate=0.03, num_leaves=31,
                                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8, min_child_samples=10,
                                       random_state=7002, n_jobs=1, verbose=-1),
      "xgb": lambda: xgb.XGBRegressor(objective="reg:absoluteerror", n_estimators=1200, learning_rate=0.03,
                                      max_depth=6, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                                      random_state=7003, n_jobs=1, tree_method="hist"),
      "hgb": lambda: HistGradientBoostingRegressor(loss="absolute_error", max_iter=600, learning_rate=0.05,
                                                   max_leaf_nodes=31, l2_regularization=1.0, random_state=7004),
      "et":  lambda: ExtraTreesRegressor(n_estimators=600, criterion="absolute_error", max_features=0.5,
                                         min_samples_leaf=2, random_state=7005, n_jobs=-1),
      "rf":  lambda: RandomForestRegressor(n_estimators=600, criterion="absolute_error", max_features=0.5,
                                           min_samples_leaf=2, random_state=7006, n_jobs=-1),
      "ridge": lambda: make_pipeline(StandardScaler(), SplineTransformer(n_knots=5, degree=3, include_bias=False), Ridge(alpha=1.0)),
      "knn": lambda: make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=15, weights="distance")),
    }
if __name__ == "__main__":
    OOF = {"nn17": NE.NEWM6}
    t0 = time.time()
    for name, mk in models().items():
        preds = np.full(len(y), np.nan)
        for f in FOLDS:
            va = FOLDS[f]; mask = np.ones(len(y), bool); mask[va] = False
            m = mk(); m.fit(Xf[mask], y[mask]); preds[va] = m.predict(Xf[va])
        OOF[name] = preds[SUB]
        print("%-6s MAE %.4f  (%.0fs)" % (name, np.abs(YSUB-preds[SUB]).mean(), time.time()-t0), flush=True)
    np.savez_compressed(Z/"research/het_oof.npz", **OOF)
    keys = [k for k in OOF if k != "nn17"]
    print("nn17 MAE %.4f" % np.abs(YSUB-OOF["nn17"]).mean())
    # greedy forward blend (with replacement, weight 1 each step) on the union to avoid weight fitting
    pool = ["nn17"] + keys; cur = np.zeros(len(YSUB)); chosen = []
    best_mae = 1e9
    for step in range(12):
        cand = None
        for k in pool:
            mae = np.abs(YSUB-(cur*len(chosen)+OOF[k])/(len(chosen)+1)).mean()
            if cand is None or mae < cand[0]: cand = (mae, k)
        if cand[0] < best_mae - 1e-4:
            best_mae = cand[0]; chosen.append(cand[1])
            cur = np.mean([OOF[k] for k in chosen], 0)
            print("greedy step %2d add %-6s -> MAE %.4f" % (step+1, cand[1], best_mae), flush=True)
        else:
            break
    print("chosen:", chosen)
    print("simple all-NN+trees MAE %.4f" % np.abs(YSUB-np.mean([OOF[k] for k in ["nn17","cat","lgb","xgb","hgb","et","rf"]],0)).mean())
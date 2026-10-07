"""iron_line: fold-local iron models with the SAME NN recipe (target_scope=iron) and CatBoost,
compared against the V20Y iron family (e0 + k*(a0-e0), CV-best k=1.75 -> WMAPE 0.03721)."""
import os, sys, json, importlib.util, time
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
Z = Path("Z:/"); CODE = Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
DATA = Z/"repro_repo"/"work/v20y_final_20260926"/"data"
OUT = Z/"research/ironline"; OUT.mkdir(parents=True, exist_ok=True)
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s)
    sys.modules[n] = m; s.loader.exec_module(m); return m
D = load("disti", CODE/"distribution.py"); core = load("dioi", CODE/"data_io.py")
recipe = json.loads((CODE/"recipe.json").read_text(encoding="utf-8")); recipe["target_scope"] = "iron"
tr = core.read_train(DATA)
x = tr[core.ALL_FEATURES].to_numpy(float); y = tr[["tap_iron","tap_time_len"]].to_numpy(float)
FOLDS = {}
for f, src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
               ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
               ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    FOLDS[f] = np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
if __name__ == "__main__":
    mode = sys.argv[1]; seed = int(sys.argv[2]); t0 = time.time()
    out = OUT/("%s_%d.npz" % (mode, seed))
    pred = np.full(len(y), np.nan)
    for f in ("dev0","dev1","dev2"):
        va = FOLDS[f]; mask = np.ones(len(y), bool); mask[va] = False
        if mode == "nn":
            p, meta = D.fit_predict(recipe, x[mask], y[mask], x[va], seed=seed, feature_names=core.ALL_FEATURES)
            pred[va] = p[:, 0]
        else:
            from catboost import CatBoostRegressor
            m = CatBoostRegressor(iterations=2000, depth=5, learning_rate=0.03, l2_leaf_reg=10,
                                  loss_function="MAE", random_seed=seed, thread_count=1, verbose=False, allow_writing_files=False)
            m.fit(x[mask], y[mask, 0]); pred[va] = m.predict(x[va])
    np.savez_compressed(out, pred=pred)
    print(mode, seed, "done %.0fs" % (time.time()-t0), flush=True)
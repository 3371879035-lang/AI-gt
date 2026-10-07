"""train_bag: like train_seed_pool but each fit uses an 80% row subsample (bootstrap without replacement).
Fold models + full model. Usage: python train_bag.py <seed>"""
import os, sys, json, importlib.util, time
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
Z = Path("Z:/"); CODE = Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
DATA = Z/"repro_repo"/"work/v20y_final_20260926"/"data"
OUT = Z/"research/newpool5"; POOL = OUT/"pool"; POOL.mkdir(parents=True, exist_ok=True)
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s)
    sys.modules[n] = m; s.loader.exec_module(m); return m
D = load("distb", CODE/"distribution.py"); core = load("diob", CODE/"data_io.py")
recipe = json.loads((CODE/"recipe.json").read_text(encoding="utf-8"))
tr = core.read_train(DATA); te = core.read_test(DATA)
x = tr[core.ALL_FEATURES].to_numpy(float); y = tr[["tap_iron","tap_time_len"]].to_numpy(float)
xe = te[core.ALL_FEATURES].to_numpy(float)
FOLDS = {}
for f, src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
               ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
               ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    FOLDS[f] = np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
if __name__ == "__main__":
    seed = int(sys.argv[1]); tag = "bag"; t0 = time.time()
    rng = np.random.default_rng(seed)
    for f in ("dev0","dev1","dev2"):
        out = POOL/("%s__%d__%s.npz" % (tag, seed, f))
        if out.exists(): continue
        va = FOLDS[f]; mask = np.ones(len(x), bool); mask[va] = False
        idx = np.where(mask)[0]; sub = rng.choice(idx, round(0.8*len(idx)), replace=False)
        pred, meta = D.fit_predict(recipe, x[sub], y[sub], x[va], seed=seed, feature_names=core.ALL_FEATURES)
        np.savez_compressed(out, time=np.asarray(pred[:, 1], float), epochs=np.array(meta["selected_epochs"]))
        print("fold", f, "epochs", meta["selected_epochs"], flush=True)
    out = OUT/("pred_%d_full.npz" % seed)
    if not out.exists():
        sub = rng.choice(len(x), round(0.8*len(x)), replace=False)
        pred, meta = D.fit_predict(recipe, x[sub], y[sub], xe, seed=seed, feature_names=core.ALL_FEATURES)
        np.savez_compressed(out, pred=pred, selected_epochs=np.array(meta["selected_epochs"]))
        print("full epochs", meta["selected_epochs"], flush=True)
    print("bag seed %d done %.0fs" % (seed, time.time()-t0))
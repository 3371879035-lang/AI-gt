"""train_seed_pool: train experts with the EXACT submitted recipe (deliverable recipe.json + distribution.py).
For one seed: full-data model -> 322 test predictions; 3 fold models -> fold-space 'time' arrays.
Writes: Z:/research/newpool2/pred_{seed}_full.npz  and  Z:/research/newpool2/pool/{tag}__{seed}__{fold}.npz
Usage: python train_seed_pool.py <seed> [tag]"""
import os, sys, json, importlib.util, time
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
Z = Path("Z:/"); CODE = Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
DATA = Z/"repro_repo"/"work/v20y_final_20260926"/"data"
OUT = Z/"research/newpool2"; POOL = OUT/"pool"; POOL.mkdir(parents=True, exist_ok=True)
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s)
    sys.modules[n] = m; s.loader.exec_module(m); return m
D = load("dist", CODE/"distribution.py"); core = load("dio", CODE/"data_io.py")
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
    seed = int(sys.argv[1]); tag = sys.argv[2] if len(sys.argv) > 2 else "d16"
    t0 = time.time()
    # fold models first (smaller), then full
    for f in ("dev0","dev1","dev2"):
        out = POOL/("%s__%d__%s.npz" % (tag, seed, f))
        if out.exists(): print("cached", out.name); continue
        va = FOLDS[f]; mask = np.ones(len(x), bool); mask[va] = False
        pred, meta = D.fit_predict(recipe, x[mask], y[mask], x[va], seed=seed, feature_names=core.ALL_FEATURES)
        np.savez_compressed(out, time=np.asarray(pred[:, 1], float), epochs=np.array(meta["selected_epochs"]))
        print("fold", f, "epochs", meta["selected_epochs"], out.name, flush=True)
    out = OUT/("pred_%d_full.npz" % seed)
    if not out.exists():
        pred, meta = D.fit_predict(recipe, x, y, xe, seed=seed, feature_names=core.ALL_FEATURES)
        np.savez_compressed(out, pred=pred, selected_epochs=np.array(meta["selected_epochs"]))
        print("full epochs", meta["selected_epochs"], out.name, flush=True)
    print("seed %d done in %.0fs" % (seed, time.time()-t0))
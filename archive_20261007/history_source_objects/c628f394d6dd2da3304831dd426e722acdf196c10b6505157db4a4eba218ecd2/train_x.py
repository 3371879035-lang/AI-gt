"""train_x: fold + full models for a variant of the PATCHED recipe (mixup/noise/EMA/quantiles).
Usage: python train_x.py <variant> <seed>"""
import os, sys, json, importlib.util
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
Z = Path("Z:/")
CODE = Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
DATA = Z/"repro_repo"/"work/v20y_final_20260926"/"data"
OUT = Z/"research/xpool"; POOL = OUT/"pool"; POOL.mkdir(parents=True, exist_ok=True)
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s)
    sys.modules[n] = m; s.loader.exec_module(m); return m
D = load("distx", r"Z:\driver\distribution_x.py"); core = load("diox", CODE/"data_io.py")
BASE = json.loads((CODE/"recipe.json").read_text(encoding="utf-8")); BASE["inner_fraction"] = 0.3
VAR = {
    "x1": {"mixup_alpha": 0.2},
    "x2": {"mixup_alpha": 0.4},
    "x3": {"input_noise": 0.01},
    "x4": {"input_noise": 0.03},
    "x5": {"ema_decay": 0.995},
    "x6": {"quantiles": [0.05, 0.5, 0.95]},
    "x7": {"quantiles": [0.25, 0.5, 0.75]},
    "x8": {"mixup_alpha": 0.2, "ema_decay": 0.99},
}
tr = core.read_train(DATA); te = core.read_test(DATA)
x = tr[core.ALL_FEATURES].to_numpy(float); y = tr[["tap_iron","tap_time_len"]].to_numpy(float)
xe = te[core.ALL_FEATURES].to_numpy(float)
FOLDS = {}
for f, src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
               ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
               ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    FOLDS[f] = np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
if __name__ == "__main__":
    name, seed = sys.argv[1], int(sys.argv[2])
    cfg = dict(BASE); cfg.update(VAR[name])
    for f in ("dev0","dev1","dev2"):
        out = POOL/("%s__%d__%s.npz" % (name, seed, f))
        if out.exists(): continue
        va = FOLDS[f]; mask = np.ones(len(x), bool); mask[va] = False
        pred, meta = D.fit_predict(cfg, x[mask], y[mask], x[va], seed=seed, feature_names=core.ALL_FEATURES)
        np.savez_compressed(out, time=np.asarray(pred[:,1],float), epochs=np.array(meta["selected_epochs"]))
    out = OUT/("pred_%s_%d_full.npz" % (name, seed))
    if not out.exists():
        pred, meta = D.fit_predict(cfg, x, y, xe, seed=seed, feature_names=core.ALL_FEATURES)
        np.savez_compressed(out, pred=pred, selected_epochs=np.array(meta["selected_epochs"]))
    print(name, seed, "done", flush=True)
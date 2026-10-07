"""train_cfg: fold models (dev0/1/2) + full model for a NAMED config variant (cfgpool)."""
import os, sys, json, importlib.util
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
Z = Path("Z:/"); CODE = Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
DATA = Z/"repro_repo"/"work/v20y_final_20260926"/"data"
OUT = Z/"research/cfgpool"; POOL = OUT/"pool"; POOL.mkdir(parents=True, exist_ok=True)
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s)
    sys.modules[n] = m; s.loader.exec_module(m); return m
D = load("distc", Path(r"Z:\driver\distribution_x.py")); core = load("dioc", CODE/"data_io.py")
BASE = json.loads((CODE/"recipe.json").read_text(encoding="utf-8"))
CFG = {
    "c1": {"batch_size": 128, "learning_rate": 0.002},
    "c2": {"weight_decay": 0.003, "aux_weight": 0.1},
    "c3": {"epochs": 300, "aux_weight": 0.3},
    "c4": {"epochs": 500},
    "c5": {"width": 20},
    "c6": {"width": 12, "weight_decay": 0.001},
    "c7": {"inner_fraction": 0.1},
    "c8": {"inner_fraction": 0.3},
    "c9": {"eval_every": 2, "patience": 20},
    "c10": {"min_epochs": 150},
    "c11": {"patience": 1000, "min_epochs": 300},
    "c12": {"mode": "auxiliary_quantiles", "aux_weight": 0.2},
    "c13": {"inner_fraction": 0.35},
    "c14": {"inner_fraction": 0.25},
    "o1": {"width": 24, "depth": 3, "learning_rate": 0.00030386462911361357, "weight_decay": 0.018579542874669303, "aux_weight": 0.15167817169817954, "batch_size": 256, "epochs": 300, "patience": 60, "min_epochs": 60, "inner_fraction": 0.25597460602734246, "quantiles": [0.05,0.5,0.95]},
    "d1": {"weight_decay": 0.01},
    "d2": {"width": 24},
    "d3": {"depth": 3},
    "d4": {"aux_weight": 0.35},
    "d5": {"learning_rate": 0.0006},
    "d6": {"epochs": 500, "patience": 60},
    "e1": {"inner_fraction": 0.3, "width": 20},
    "e2": {"inner_fraction": 0.3, "aux_weight": 0.3},
    "e3": {"inner_fraction": 0.3, "epochs": 500},
    "e4": {"inner_fraction": 0.3, "patience": 60},
    "e5": {"inner_fraction": 0.3, "weight_decay": 0.01},
    "e6": {"inner_fraction": 0.3, "batch_size": 512},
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
    cfg = dict(BASE); cfg.update(CFG[name])
    for f in ("dev0","dev1","dev2"):
        out = POOL/("%s__%d__%s.npz" % (name, seed, f))
        if out.exists(): continue
        va = FOLDS[f]; mask = np.ones(len(x), bool); mask[va] = False
        pred, meta = D.fit_predict(cfg, x[mask], y[mask], x[va], seed=seed, feature_names=core.ALL_FEATURES)
        np.savez_compressed(out, time=np.asarray(pred[:, 1], float), epochs=np.array(meta["selected_epochs"]))
    out = OUT/("pred_%s_%d_full.npz" % (name, seed))
    if not out.exists():
        pred, meta = D.fit_predict(cfg, x, y, xe, seed=seed, feature_names=core.ALL_FEATURES)
        np.savez_compressed(out, pred=pred, selected_epochs=np.array(meta["selected_epochs"]))
    print(name, seed, "done", flush=True)
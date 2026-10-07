"""train_rnd: train one random-recipe variant (index -> deterministic RNG config), folds + full.
Usage: python train_rnd.py <index> [group]"""
import os, sys, json, importlib.util
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
Z = Path("Z:/"); CODE = Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
DATA = Z/"repro_repo"/"work/v20y_final_20260926"/"data"
OUT = Z/"research/rndpool"; POOL = OUT/"pool"; POOL.mkdir(parents=True, exist_ok=True)
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s)
    sys.modules[n] = m; s.loader.exec_module(m); return m
D = load("distr", CODE/"distribution.py"); core = load("dior", CODE/"data_io.py")
BASE = json.loads((CODE/"recipe.json").read_text(encoding="utf-8"))
def sample_trust(index):
    rng = np.random.default_rng(12000 + index)
    cfg = dict(BASE)
    cfg["width"] = int(rng.choice([16,20,24]))
    cfg["depth"] = 2
    cfg["learning_rate"] = float(np.exp(rng.uniform(np.log(6e-4), np.log(1.2e-3))))
    cfg["weight_decay"] = float(np.exp(rng.uniform(np.log(1e-3), np.log(6e-3))))
    cfg["aux_weight"] = float(rng.choice([0.1,0.15,0.2,0.25,0.3]))
    cfg["batch_size"] = int(rng.choice([128,256]))
    cfg["epochs"] = int(rng.choice([300,400,500]))
    cfg["patience"] = int(rng.choice([30,40,60]))
    cfg["min_epochs"] = int(rng.choice([80,100,120]))
    cfg["inner_fraction"] = float(rng.choice([0.28,0.3,0.32]))
    cfg["min_epochs"] = min(cfg["min_epochs"], cfg["epochs"]-50)
    return cfg
def sample(index):
    rng = np.random.default_rng(9000 + index)
    cfg = dict(BASE)
    cfg["width"] = int(rng.choice([12,16,20,24,32]))
    cfg["depth"] = int(rng.choice([2,3]))
    cfg["learning_rate"] = float(np.exp(rng.uniform(np.log(5e-4), np.log(2e-3))))
    cfg["weight_decay"] = float(np.exp(rng.uniform(np.log(1e-3), np.log(1e-2))))
    cfg["aux_weight"] = float(rng.choice([0.05,0.1,0.15,0.2,0.3,0.4]))
    cfg["batch_size"] = int(rng.choice([128,256,512]))
    cfg["epochs"] = int(rng.choice([300,400,500,700]))
    cfg["patience"] = int(rng.choice([20,30,40,60,80]))
    cfg["min_epochs"] = int(rng.choice([60,80,100,150]))
    cfg["inner_fraction"] = float(rng.choice([0.25,0.28,0.3,0.32,0.35]))
    cfg["min_epochs"] = min(cfg["min_epochs"], cfg["epochs"]-50)
    return cfg
tr = core.read_train(DATA); te = core.read_test(DATA)
x = tr[core.ALL_FEATURES].to_numpy(float); y = tr[["tap_iron","tap_time_len"]].to_numpy(float)
xe = te[core.ALL_FEATURES].to_numpy(float)
FOLDS = {}
for f, src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
               ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
               ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    FOLDS[f] = np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
if __name__ == "__main__":
    idx = int(sys.argv[1]); group = sys.argv[2] if len(sys.argv) > 2 else "r"
    name = "%s%04d" % (group, idx); seed = 350000 + idx
    cfg = sample_trust(idx) if group.startswith("t") else sample(idx)
    (OUT/("cfg_%s.json" % name)).write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    for f in ("dev0","dev1","dev2"):
        out = POOL/("%s__%d__%s.npz" % (name, seed, f))
        if out.exists(): continue
        va = FOLDS[f]; mask = np.ones(len(x), bool); mask[va] = False
        pred, meta = D.fit_predict(cfg, x[mask], y[mask], x[va], seed=seed, feature_names=core.ALL_FEATURES)
        np.savez_compressed(out, time=np.asarray(pred[:, 1], float), epochs=np.array(meta["selected_epochs"]))
    out = OUT/("pred_%s_full.npz" % name)
    if not out.exists():
        pred, meta = D.fit_predict(cfg, x, y, xe, seed=seed, feature_names=core.ALL_FEATURES)
        np.savez_compressed(out, pred=pred, selected_epochs=np.array(meta["selected_epochs"]))
    print(name, "done", flush=True)
"""train_variant: train one recipe VARIANT (submitted distribution.py) - fold models + full model.
Usage: python train_variant.py <name>"""
import os, sys, json, importlib.util, time
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
Z = Path("Z:/"); CODE = Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
DATA = Z/"repro_repo"/"work/v20y_final_20260926"/"data"
OUT = Z/"research/newpool3"; POOL = OUT/"pool"; POOL.mkdir(parents=True, exist_ok=True)
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s)
    sys.modules[n] = m; s.loader.exec_module(m); return m
D = load("dist", CODE/"distribution.py"); core = load("dio", CODE/"data_io.py")
BASE = json.loads((CODE/"recipe.json").read_text(encoding="utf-8"))
tr = core.read_train(DATA); te = core.read_test(DATA)
x = tr[core.ALL_FEATURES].to_numpy(float); y = tr[["tap_iron","tap_time_len"]].to_numpy(float)
xe = te[core.ALL_FEATURES].to_numpy(float)
FOLDS = {}
for f, src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
               ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
               ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    FOLDS[f] = np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
VAR = {
 "v_w24":   {"width": 24}, "v_w32": {"width": 32}, "v_d3": {"depth": 3},
 "v_lr5":   {"learning_rate": 0.0005}, "v_aux35": {"aux_weight": 0.35},
 "v_q05":   {"quantiles": [0.05, 0.5, 0.95]}, "v_addi": {"interaction_kind": "additive"},
 "v_bs128": {"batch_size": 128}, "v_ep500": {"epochs": 500, "patience": 60, "min_epochs": 120},
 "v_if8":   {"input_features": BASE["input_features"][:8]},
}
if __name__ == "__main__":
    name = sys.argv[1]; cfg = dict(BASE); cfg.update(VAR[name]); seed = 270000 + sorted(VAR).index(name) + 1
    t0 = time.time()
    for f in ("dev0","dev1","dev2"):
        out = POOL/("%s__%d__%s.npz" % (name, seed, f))
        if out.exists(): print("cached", out.name, flush=True); continue
        va = FOLDS[f]; mask = np.ones(len(x), bool); mask[va] = False
        pred, meta = D.fit_predict(cfg, x[mask], y[mask], x[va], seed=seed, feature_names=core.ALL_FEATURES)
        np.savez_compressed(out, time=np.asarray(pred[:, 1], float), epochs=np.array(meta["selected_epochs"]))
        print(name, "fold", f, "epochs", meta["selected_epochs"], flush=True)
    out = OUT/("pred_%s_full.npz" % name)
    if not out.exists():
        pred, meta = D.fit_predict(cfg, x, y, xe, seed=seed, feature_names=core.ALL_FEATURES)
        np.savez_compressed(out, pred=pred, selected_epochs=np.array(meta["selected_epochs"]))
        print(name, "full epochs", meta["selected_epochs"], flush=True)
    print(name, "done in %.0fs" % (time.time()-t0))
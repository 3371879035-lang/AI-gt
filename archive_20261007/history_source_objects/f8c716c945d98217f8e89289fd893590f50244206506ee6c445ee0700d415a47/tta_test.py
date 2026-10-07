"""tta_test: does test-time augmentation (input jitter averaged) reduce fold MAE?
Train 3 c8-config models per fold, evaluate clean vs TTA (8 noise draws)."""
import os, sys, json, importlib.util
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
Z = Path("Z:/"); CODE = Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
DATA = Z/"repro_repo"/"work/v20y_final_20260926"/"data"
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s)
    sys.modules[n] = m; s.loader.exec_module(m); return m
D = load("disttta", CODE/"distribution.py"); core = load("diotta", CODE/"data_io.py")
BASE = json.loads((CODE/"recipe.json").read_text(encoding="utf-8")); BASE["inner_fraction"]=0.3
tr = core.read_train(DATA); te = core.read_test(DATA)
x = tr[core.ALL_FEATURES].to_numpy(float); y = tr[["tap_iron","tap_time_len"]].to_numpy(float)
FOLDS = {}
for f, src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
               ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
               ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    FOLDS[f] = np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
if __name__ == "__main__":
    import torch
    sd = x.std(0)
    for si, seed in enumerate((380001,380002,380003)):
        maes_clean=[]; maes_tta=[]
        for f in ("dev0","dev1","dev2"):
            va = FOLDS[f]; mask = np.ones(len(x), bool); mask[va]=False
            pred, meta = D.fit_predict(BASE, x[mask], y[mask], x[va], seed=seed, feature_names=core.ALL_FEATURES)
            clean = np.asarray(pred[:,1],float)
            draws=[]
            rng = np.random.default_rng(seed+hash(f)%1000)
            for _ in range(8):
                xn = x[va] + rng.normal(0, 0.02, size=(len(va),1))*sd[None,:]
                pd_, _ = D.fit_predict(BASE, x[mask], y[mask], xn, seed=seed, feature_names=core.ALL_FEATURES)
                draws.append(np.asarray(pd_[:,1],float))
            tta = np.mean(draws,0)
            maes_clean.append(float(np.abs(y[va,1]-clean).mean())); maes_tta.append(float(np.abs(y[va,1]-tta).mean()))
        print("seed %d: clean MAE %.4f | TTA %.4f | delta %+.5f (%s)" % (seed, np.mean(maes_clean), np.mean(maes_tta), np.mean(maes_tta)-np.mean(maes_clean), ["%.4f/%.4f"%(a,b) for a,b in zip(maes_clean,maes_tta)]), flush=True)
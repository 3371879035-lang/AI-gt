"""gen_refiner: nested-OOF refiner experiment (NO leakage).
For each outer fold f (val_f):
  - train base NN on val_g -> predict val_h  (OOF feature for val_h rows)
  - train base NN on val_h -> predict val_g  (OOF feature for val_g rows)
  - val_f feature = the standard c8 fold prediction (model trained on val_g+val_h)
  - train refiner recipe on [X + base_pred] over val_g+val_h, predict val_f
  - compare MAE(refiner) vs MAE(base) on val_f
Usage: python gen_refiner.py <fold>"""
import os, sys, json, importlib.util
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
Z = Path("Z:/"); CODE = Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
DATA = Z/"repro_repo"/"work/v20y_final_20260926"/"data"
OUT = Z/"research/refiner"; OUT.mkdir(parents=True, exist_ok=True)
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s)
    sys.modules[n] = m; s.loader.exec_module(m); return m
D = load("distr", CODE/"distribution.py"); core = load("diorf", CODE/"data_io.py")
BASE = json.loads((CODE/"recipe.json").read_text(encoding="utf-8")); BASE["inner_fraction"] = 0.3
tr = core.read_train(DATA); te = core.read_test(DATA)
x = tr[core.ALL_FEATURES].to_numpy(float); y = tr[["tap_iron","tap_time_len"]].to_numpy(float)
xe = te[core.ALL_FEATURES].to_numpy(float)
FOLDS = {}
for f, src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
               ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
               ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    FOLDS[f] = np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
FL = ("dev0","dev1","dev2")
if __name__ == "__main__":
    f = sys.argv[1]; seed = {"dev0":410001,"dev1":410002,"dev2":410003}[f]
    others = [g for g in FL if g != f]
    g, h = others
    va_f, va_g, va_h = FOLDS[f], FOLDS[g], FOLDS[h]
    def fit_predict_on(train_ids, eval_ids, s):
        mask = np.isin(np.arange(len(x)), train_ids)
        pred, meta = D.fit_predict(BASE, x[mask], y[mask], x[eval_ids], seed=s, feature_names=core.ALL_FEATURES)
        return np.asarray(pred[:,1],float), meta
    # inner OOF features
    p_g, _ = fit_predict_on(va_g, va_h, seed)          # trained on val_g, predicts val_h
    p_h, _ = fit_predict_on(va_h, va_g, seed)          # trained on val_h, predicts val_g
    # val_f feature: existing c8 fold predictions averaged over the 36 seeds
    seeds = [340001,340002,340003]+[340021+i for i in range(9)]+[340051+i for i in range(12)]+[340063+i for i in range(12)]
    pf = np.mean([np.load(Z/"research/cfgpool/pool"/("c8__%d__%s.npz" % (s, f)))["time"] for s in seeds],0)
    # build refiner training set
    tr_ids = np.concatenate([va_g, va_h])
    feat_tr = np.full(len(tr_ids), np.nan)
    lab = np.concatenate([FOLDS[g], FOLDS[h]])  # fold ids for ordering
    # assign features: rows in va_g get p_h, rows in va_h get p_g
    order = np.argsort(tr_ids)
    # build via masks on the original index space
    feat_full = np.full(len(x), np.nan)
    feat_full[va_g] = p_h; feat_full[va_h] = p_g; feat_full[va_f] = pf
    Xr = np.column_stack([x, feat_full])
    names = list(core.ALL_FEATURES) + ["base_pred"]
    cfg = dict(BASE); cfg["input_features"] = list(BASE["input_features"]) + ["base_pred"]
    mask_tr = np.zeros(len(x), bool); mask_tr[tr_ids] = True
    pred, meta = D.fit_predict(cfg, Xr[mask_tr], y[mask_tr], np.column_stack([x[va_f], feat_full[va_f]]), seed=seed, feature_names=names)
    ref = np.asarray(pred[:,1],float)
    base = pf
    mae_base = float(np.abs(y[va_f,1]-base).mean()); mae_ref = float(np.abs(y[va_f,1]-ref).mean())
    np.savez_compressed(OUT/("ref_%s.npz" % f), va=va_f, base=base, ref=ref, epochs=meta["selected_epochs"])
    print("%s: base MAE %.4f | refiner %.4f | delta %+.5f (epochs %s)" % (f, mae_base, mae_ref, mae_ref-mae_base, meta["selected_epochs"]), flush=True)
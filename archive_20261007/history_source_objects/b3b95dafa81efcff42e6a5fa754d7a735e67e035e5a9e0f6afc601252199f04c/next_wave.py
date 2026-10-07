"""next_wave: (a) TTA proper, (b) pseudo-labeling leak-free test, (c) spout-specific models.
Each writes a small result line to Z:/logs/nextwave_<name>.txt"""
import os, sys, json, importlib.util
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
Z = Path("Z:/"); CODE = Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
DATA = Z/"repro_repo"/"work/v20y_final_20260926"/"data"
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s)
    sys.modules[n] = m; s.loader.exec_module(m); return m
D = load("distw", CODE/"distribution.py"); core = load("diow", CODE/"data_io.py")
BASE = json.loads((CODE/"recipe.json").read_text(encoding="utf-8")); BASE["inner_fraction"] = 0.3
tr = core.read_train(DATA); te = core.read_test(DATA)
x = tr[core.ALL_FEATURES].to_numpy(float); y = tr[["tap_iron","tap_time_len"]].to_numpy(float)
FOLDS = {}
for f, src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
               ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
               ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    FOLDS[f] = np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
FL = ("dev0","dev1","dev2")
def train_eval(train_ids, eval_ids, seed, Xo=None):
    Xs = x if Xo is None else Xo
    mask = np.isin(np.arange(len(x)), train_ids)
    pred, meta = D.fit_predict(BASE, Xs[mask], y[mask], Xs[eval_ids], seed=seed, feature_names=core.ALL_FEATURES)
    return np.asarray(pred[:,1],float)
if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "spout":
        res = []
        for f in FL:
            va = FOLDS[f]; tr_ids = np.setdiff1d(np.arange(len(x)), va)
            sp_va = x[va][:, -1].astype(int)  # last column is spout_no? check names
            # find spout column index
            si = list(core.ALL_FEATURES).index("spout_no")
            sp_va = x[va][:, si].astype(int); sp_tr = x[tr_ids][:, si].astype(int)
            preds = np.zeros(len(va))
            for s in (1, 2):
                m_tr = tr_ids[sp_tr == s]; m_va = np.where(sp_va == s)[0]
                if len(m_va) == 0: continue
                p = train_eval(m_tr, va[m_va], 420000 + f.__hash__() % 100 + s)
                preds[m_va] = p
            pooled = train_eval(tr_ids, va, 430000 + (hash(f) % 100))
            mae_sp = float(np.abs(y[va,1]-preds).mean()); mae_po = float(np.abs(y[va,1]-pooled).mean())
            res.append((f, mae_sp, mae_po))
        out = "; ".join("%s spout %.4f pooled %.4f delta %+.5f" % (f, a, b, a-b) for f, a, b in res)
    elif mode == "tta":
        res = []
        for f in FL:
            va = FOLDS[f]; tr_ids = np.setdiff1d(np.arange(len(x)), va)
            base = train_eval(tr_ids, va, 440000 + (hash(f) % 100))
            rng = np.random.default_rng(440000 + (hash(f) % 100)); sd = x.std(0)
            draws = []
            for _ in range(8):
                Xn = x.copy(); Xn[va] = Xn[va] + rng.normal(0, 0.01, size=(len(va), 1))*sd[None, :]
                draws.append(train_eval(tr_ids, va, 440000 + (hash(f) % 100), Xo=Xn))
            tta = np.mean(draws, 0)
            res.append((f, float(np.abs(y[va,1]-base).mean()), float(np.abs(y[va,1]-tta).mean())))
        out = "; ".join("%s base %.4f tta %.4f delta %+.5f" % (f, a, b, b-a) for f, a, b in res)
    elif mode == "pseudo":
        res = []
        for f in FL:
            va = FOLDS[f]; tr_ids = np.setdiff1d(np.arange(len(x)), va)
            rng = np.random.default_rng(450000 + (hash(f) % 100)); perm = rng.permutation(va)
            A, B = perm[:len(perm)//2], perm[len(perm)//2:]
            base = train_eval(tr_ids, va, 450000 + (hash(f) % 100))
            pb = np.full(2, np.nan); pb[1] = float(np.abs(y[B,1]-base[np.isin(va, B)]).mean())
            # pseudo-label A with base, retrain on tr + A(pseudo), eval on B
            Xa = np.vstack([x[tr_ids], x[A]]); ya = np.vstack([y[tr_ids], np.column_stack([y[A,0], base[np.isin(va, A)]])])
            pm, meta = D.fit_predict(BASE, Xa, ya, x[B], seed=450000 + (hash(f) % 100), feature_names=core.ALL_FEATURES)
            pm = np.asarray(pm[:,1],float)
            res.append((f, pb[1], float(np.abs(y[B,1]-pm).mean())))
        out = "; ".join("%s base(B) %.4f pseudo %.4f delta %+.5f" % (f, a, b, b-a) for f, a, b in res)
    else:
        out = "unknown mode"
    p = Path(r"Z:\logs")/("nextwave_%s.txt" % mode)
    p.write_text(out + chr(10), encoding="utf-8")
    print(out, flush=True)
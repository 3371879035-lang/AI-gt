import os, sys, json, hashlib, pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
AI2 = pathlib.Path(r"D:\AI+钢铁2\research\20261002_until22")
SRC = AI2 / "user_requested_E235" / "MODEL_REPRODUCTION"
sys.path.insert(0, str(SRC))
from warm_sharpness import JointExperts

def metric(y, p):
    w = np.abs(y - p).sum(axis=0) / np.abs(y).sum(axis=0)
    return {"wmape_iron": float(w[0]), "wmape_time": float(w[1]),
            "score": float(100 - 50 * w.sum()),
            "mae_time": float(np.abs(y[:,1]-p[:,1]).mean())}

def sha(p):
    h=hashlib.sha256(); h.update(pathlib.Path(p).read_bytes()); return h.hexdigest()

def predict_bank(model, x):
    # Saved E235 model contains all 13 sealed experts and source/checkpoint state.
    inputs = model.network.inputs(np.asarray(x, dtype=float))
    with __import__('torch').no_grad():
        vals = model.network.values(inputs).detach().cpu().numpy().astype(np.float64)
    return vals

def fit_residual(train_bank, train_parent, train_y):
    # Fixed, non-tuned structure: centered disagreement bank only, train-fit scale,
    # one declared ridge value. No intercept or parent column is allowed.
    X = train_bank - train_bank.mean(axis=1, keepdims=True)
    scale = X.std(axis=0)
    scale[scale < 1e-12] = 1.0
    Z = X / scale
    r = train_y[:,1] - train_parent[:,1]
    lam = 0.01
    beta = np.linalg.solve(Z.T @ Z + lam*np.eye(Z.shape[1]), Z.T @ r)
    return train_bank.mean(axis=1), scale, beta

def main():
    z=np.load(AI2/'data'/'dataset.npz', allow_pickle=True)
    X=z['X'].astype(float); y=z['y'].astype(float)
    rows=[]
    for d in range(3):
        tag=f'dev{d}'
        pmod=AI2/'artifacts'/f'E235_WarmExpertSharpness__{tag}'/'model.pt'
        pparent=AI2/'data'/'parents_w07'/tag/'predictions.npz'
        pvalid=AI2/'artifacts'/f'E235_WarmExpertSharpness__{tag}'/'predictions.npz'
        pm=np.load(pparent); pv=np.load(pvalid)
        train_idx=pm['train_idx'].astype(int); valid_idx=pm['valid_idx'].astype(int)
        assert np.array_equal(valid_idx, pv['valid_idx'])
        model=JointExperts.load(str(pmod))
        # E235 warm model's parent is W07; model prediction is the frozen E235 per-fold baseline.
        pred_train=model.predict(X[train_idx], pm['train_oof'])
        pred_valid=model.predict(X[valid_idx], pm['valid_pred'])
        assert np.allclose(pred_valid, pv['pred'], rtol=0, atol=0), f'baseline mismatch {tag}'
        bank_train=predict_bank(model, X[train_idx]); bank_valid=predict_bank(model, X[valid_idx])
        mean, scale, beta=fit_residual(bank_train, pred_train, y[train_idx])
        def apply(bank, base):
            Z=(bank-bank.mean(axis=1,keepdims=True))/scale
            out=base.copy(); out[:,1] += Z @ beta; return out
        new_train=apply(bank_train,pred_train); new_valid=apply(bank_valid,pred_valid)
        rows.append({"fold":tag,"n_train":len(train_idx),"n_valid":len(valid_idx),
          "base_train":metric(y[train_idx],pred_train),"new_train":metric(y[train_idx],new_train),
          "base_valid":metric(y[valid_idx],pred_valid),"new_valid":metric(y[valid_idx],new_valid),
          "delta_valid_score":metric(y[valid_idx],new_valid)['score']-metric(y[valid_idx],pred_valid)['score'],
          "beta":beta.tolist(),"train_idx_sha256":hashlib.sha256(train_idx.tobytes()).hexdigest(),
          "valid_idx_sha256":hashlib.sha256(valid_idx.tobytes()).hexdigest(),"model_sha256":sha(pmod)})
    result={"schema":"e235_fixed_disagreement_residual_probe_v1","rows":rows,
      "lambda":0.01,"structure":"centered 13-expert Time disagreement, train-fit feature scale, fixed ridge; Iron exact frozen",
      "official_score":None,"candidate":False}
    ROOT.mkdir(parents=True,exist_ok=True)
    (ROOT/'LOCAL_PROBE.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__': main()

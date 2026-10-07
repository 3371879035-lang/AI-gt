from __future__ import annotations

"""Fixed covariate-shift weighted joint predictor.

The domain classifier sees only X (outer-valid X is unlabeled covariate data).
No parent prediction, residual, outer y, gate, or parameter sweep is used.
The resulting density ratio changes the training measure for a two-target
log-space MLP, which is a different mechanism from the previous output-side
corrections.
"""
import hashlib, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression

ROOT = Path(r"D:\AI+钢铁4\research\dual_oof5_v1\covariate_shift_v1")
DATA = Path(r"D:\AI+钢铁4\research\dual_oof5_v1\remote_package\dataset.npz")
PARENT = DATA.parent / "parents_w07"
ROOT.mkdir(parents=True, exist_ok=True)

def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

def wmape(y, p):
    return (np.abs(y-p).sum(0) / np.abs(y).sum(0)).astype(float)

def robust(a):
    med=np.median(a,axis=0); mad=1.4826*np.median(np.abs(a-med),axis=0)
    return med.astype(np.float32), np.where(mad>1e-7,mad,1.0).astype(np.float32)

ds=np.load(DATA,allow_pickle=True)
X=np.asarray(ds['X'],dtype=np.float32); y=np.asarray(ds['y'],dtype=np.float32)
report={"schema":"covariate_shift_weighted_joint_v1","status":"COMPLETED",
        "source":{"dataset_sha256":sha(DATA),"method":"X-only domain-ratio weighted log-target joint MLP; no labels from outer valid"},"folds":{}}

for dev in (0,1,2):
    z=np.load(PARENT/f"dev{dev}"/"predictions.npz",allow_pickle=True)
    tr=z['train_idx'].astype(int); va=z['valid_idx'].astype(int)
    d=ROOT/f"dev{dev}"; d.mkdir(exist_ok=True)
    parent=np.asarray(z['valid_pred'],dtype=np.float32)
    # Domain ratio uses only covariates. The standardizer is fit on the source
    # train rows; the fixed ratio cap is a contract value, not tuned.
    med,sc=robust(X[tr]); xx=(X-med)/sc
    domx=np.vstack([xx[tr],xx[va]]); domy=np.r_[np.zeros(len(tr)),np.ones(len(va))]
    clf=LogisticRegression(C=1.0,max_iter=300,solver='lbfgs',random_state=260927+dev)
    clf.fit(domx,domy)
    prob=np.clip(clf.predict_proba(xx[tr])[:,1],1e-4,1-1e-4)
    ratio=(prob/(1-prob))*(len(tr)/max(len(va),1))
    ratio=np.clip(ratio,0.2,5.0); ratio=ratio/ratio.mean()
    # target transform is fit from source train only.
    eps=1e-4*np.median(y[tr],axis=0)
    yt=np.log(np.maximum(y,eps)).astype(np.float32)
    ym=np.median(yt[tr],axis=0); ys=1.4826*np.median(np.abs(yt[tr]-ym),axis=0)
    ys=np.where(ys>1e-7,ys,1.).astype(np.float32)
    yn=(yt-ym)/ys
    torch.manual_seed(260927+dev); np.random.seed(260927+dev); random.seed(260927+dev)
    torch.use_deterministic_algorithms(True)
    model=nn.Sequential(nn.Linear(X.shape[1],32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,2)).float()
    opt=torch.optim.Adam(model.parameters(),lr=0.001)
    def pred(ix):
        with torch.no_grad(): out=model(torch.from_numpy(xx[ix])).numpy()
        return np.exp(out*ys+ym)
    curves=[]
    for step in range(501):
        if step in (0,100,200,300,400,500):
            pv=pred(va); curves.append({"step":step,"valid_wmape":wmape(y[va],pv).tolist(),"train_wmape":wmape(y[tr],pred(tr)).tolist()})
            torch.save({"model":model.state_dict(),"optimizer":opt.state_dict(),"step":step,"ratio":ratio,"numpy_rng":np.random.get_state(),"torch_rng":torch.get_rng_state()},ROOT/f"dev{dev}"/f"checkpoint_{step:04d}.pt")
        if step==500: break
        rng=np.random.default_rng(260927+dev+step); idx=rng.choice(len(tr),size=128,replace=True,p=ratio/ratio.sum())
        xb=torch.from_numpy(xx[tr[idx]]); target=torch.from_numpy(yn[tr[idx]]); ww=torch.from_numpy(ratio[idx]).float()
        opt.zero_grad(); out=model(xb); loss=(torch.nn.functional.smooth_l1_loss(out,target,reduction='none').mean(1)*ww).mean(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.0); opt.step()
    pv=pred(va); gain=wmape(y[va],parent)-wmape(y[va],pv)
    np.savez_compressed(d/'prediction.npz',valid_idx=va,pred=pv,ratio=ratio)
    fr={"train_rows":int(len(tr)),"valid_rows":int(len(va)),"domain_ratio":{"min":float(ratio.min()),"max":float(ratio.max()),"mean":float(ratio.mean())},"wmape_parent":wmape(y[va],parent).tolist(),"wmape_candidate":wmape(y[va],pv).tolist(),"gain_vs_parent":gain.tolist(),"curves":curves,"config":{"seed":260927+dev,"updates":500,"ratio_cap":[0.2,5.0],"no_outer_valid_y":True},"prediction_sha256":sha(d/'prediction.npz')}
    (d/'RESULT.json').write_text(json.dumps(fr,ensure_ascii=False,indent=2),encoding='utf-8'); report['folds'][f'dev{dev}']=fr
report['all_folds_both_positive']=all(all(v>0 for v in f['gain_vs_parent']) for f in report['folds'].values())
report['mean_gain']=np.mean([f['gain_vs_parent'] for f in report['folds'].values()],axis=0).tolist()
(ROOT/'RESULT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'all_folds_both_positive':report['all_folds_both_positive'],'mean_gain':report['mean_gain'],'folds':{k:v['gain_vs_parent'] for k,v in report['folds'].items()}},ensure_ascii=False))

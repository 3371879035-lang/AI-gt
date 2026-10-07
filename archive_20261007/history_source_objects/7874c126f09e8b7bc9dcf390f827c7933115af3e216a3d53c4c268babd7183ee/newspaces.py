"""DreamRSI round: NEW feature spaces
 (C) Random Fourier Features (1024-d kernel space) + Ridge  -> third function class
 (A) Autoencoder latent space (self-supervised on train+test features, no labels) -> model-made features"""
import os, sys, time, csv, json
from pathlib import Path
import numpy as np, torch, torch.nn as nn
torch.set_num_threads(int(os.environ.get('TORCH_THREADS','8')))
D=Path('/root/autodl-tmp/kit/data')
def feats(p,sp=None):
    with open(p,encoding='utf-8-sig',newline='') as fh:
        r=csv.reader(fh); hdr=next(r); rows=[x for x in r if x]
    A=np.array([[float(v) for v in x[1:]] for x in rows],dtype=np.float64)
    if sp is not None:
        with open(sp,encoding='utf-8-sig',newline='') as fh:
            rr=csv.DictReader(fh); A=np.hstack([A,np.array([[float(x['spout_no'])] for x in rr])])
    return A
X=feats(D+'/train_features.csv',D+'/train_samples.csv')
XE=feats(D+'/test_features.csv',D+'/test_samples.csv')
with open(D+'/train_samples.csv',encoding='utf-8-sig',newline='') as fh:
    Y=np.array([[float(r['tap_iron']),float(r['tap_time_len'])] for r in csv.DictReader(fh)])
z=np.load(str(D/'yardstick.npz')); folds={k:z[k] for k in z.files}
def wm(p,y): return float(np.abs(p-y).sum()/np.abs(y).sum())
MU=X.mean(0); SD=X.std(0)+1e-9
Xz=(X-MU)/SD; XEz=(XE-MU)/SD
rng=np.random.default_rng(0)
def rff(Z,DIM=1024,gamma=None):
    gam=gamma if gamma else 1.0/Z.shape[1]
    W=rng.normal(0,np.sqrt(2*gam),(Z.shape[1],DIM)); b=rng.uniform(0,2*np.pi,DIM)
    return np.sqrt(2.0/DIM)*np.cos(Z@W+b)
def eval_blend(pred_by_fold,tname,ti):
    out=[]
    for f in range(3):
        base=folds['dev%d_base'%f][:,ti]; yv=folds['dev%d_y'%f][:,ti]; pr=pred_by_fold[f]
        c=pr-(pr.mean()-base.mean())
        out.append(max(wm(base,yv)-wm((1-w)*base+w*c,yv) for w in (0.05,0.1,0.2,0.3,0.5,0.8)))
        print("  %s fold%d MAE %.3f (inc %.3f) gain_best %+.5f"%(tname,f,np.abs(pr-yv).mean(),np.abs(base-yv).mean(),out[-1]),flush=True)
    print("SUMMARY %s: mean %+.5f min %+.5f"%(tname,np.mean(out),np.min(out)),flush=True)
    return out
# ---------- (C) RFF + Ridge ----------
from sklearn.linear_model import Ridge
for DIM in (512,2048):
    PH=rff(Xz,DIM); 
    for tname,ti in (('iron',0),('time',1)):
        preds={}
        for f in range(3):
            idxs=np.concatenate([folds['dev%d_idx'%g] for g in range(3) if g!=f]); va=folds['dev%d_idx'%f]
            m=Ridge(alpha=1.0).fit(PH[idxs],Y[idxs,ti]); preds[f]=m.predict(PH[va])
        eval_blend(preds,'rff%d_%s'%(DIM,tname),ti)
# ---------- (A) Autoencoder latent ----------
class AE(nn.Module):
    def __init__(s,d=22,k=16):
        super().__init__(); s.e=nn.Sequential(nn.Linear(d,64),nn.GELU(),nn.Linear(64,k))
        s.d=nn.Sequential(nn.Linear(k,64),nn.GELU(),nn.Linear(64,d))
    def forward(s,x): return s.d(s.e(x)),s.e(x)
XA=np.vstack([Xz,XEz]); XA_t=torch.tensor(XA,dtype=torch.float32,device='cuda')
for K in (8,32):
    torch.manual_seed(0); ae=AE(22,K).to('cuda'); opt=torch.optim.AdamW(ae.parameters(),lr=3e-3,weight_decay=1e-5)
    for ep in range(1500):
        opt.zero_grad(); rec,lat=ae(XA_t); loss=((rec-XA_t)**2).mean(); loss.backward(); opt.step()
    with torch.no_grad(): LAT=ae.e(XA_t).cpu().numpy()
    LTR=LAT[:len(X)]
    print("AE latent k=%d trained (recon %.4f)"%(K,float(loss)),flush=True)
    for tname,ti in (('iron',0),('time',1)):
        preds={}
        for f in range(3):
            idxs=np.concatenate([folds['dev%d_idx'%g] for g in range(3) if g!=f]); va=folds['dev%d_idx'%f]
            Xtr=np.hstack([Xz[idxs],LTR[idxs]]); Xva=np.hstack([Xz[va],LTR[va]])
            import lightgbm as lgb
            m=lgb.LGBMRegressor(objective='regression_l1',n_estimators=600,learning_rate=0.03,num_leaves=31,
                                min_child_samples=20,n_jobs=8,random_state=1,verbose=-1)
            m.fit(Xtr,Y[idxs,ti]); preds[f]=m.predict(Xva)
        eval_blend(preds,'ae%d_%s'%(K,tname),ti)
print("DONE")
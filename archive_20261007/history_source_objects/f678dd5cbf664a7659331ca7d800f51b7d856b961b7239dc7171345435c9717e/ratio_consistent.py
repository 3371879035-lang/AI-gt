"""Ratio structure - STRICTLY deployable & consistent:
train target = iron / time_pred_OOF (labels + OOF predictions, both available)
inference    = ratio_pred * time_pred (deployment prediction only)."""
import numpy as np, json
from pathlib import Path
import lightgbm as lgb
D=Path('/root/autodl-tmp/kit/data')
import csv
def feats(p):
    with p.open(encoding='utf-8-sig',newline='') as fh:
        r=csv.reader(fh); hdr=next(r); rows=[x for x in r if x]
    return np.array([[float(v) for v in x[1:]] for x in rows])
def labs(p):
    with p.open(encoding='utf-8-sig',newline='') as fh:
        r=csv.DictReader(fh); return np.array([[float(x['tap_iron']),float(x['tap_time_len'])] for x in r])
X=feats(D/'train_features.csv'); Y=labs(D/'train_samples.csv')
z=np.load(str(D/'yardstick.npz')); folds={k:z[k] for k in z.files}
def wm(p,y): return float(np.abs(p-y).sum()/np.abs(y).sum())
# OOF incumbent time predictions per dev row (each fold's own model, excludes that fold)
time_oof={}
for f in range(3):
    idx=folds["dev%d_idx"%f]
    time_oof[f]=folds["dev%d_base"%f][:,1]
seeds=[7,17,27]
WS=[0.05,0.10,0.15,0.20]
res={}
for f in range(3):
    va=folds["dev%d_idx"%f]; yv=folds["dev%d_y"%f][:,0]
    base=folds["dev%d_base"%f][:,0]; tva=folds["dev%d_base"%f][:,1]
    others=[g for g in range(3) if g!=f]
    Xtr=np.vstack([X[folds["dev%d_idx"%g]] for g in others])
    Ytr=np.concatenate([Y[folds["dev%d_idx"%g],0] for g in others])
    Ttr=np.concatenate([time_oof[g] for g in others])          # OOF predicted time (available)
    preds=[]
    for sd in seeds:
        m=lgb.LGBMRegressor(objective='regression_l1',n_estimators=800,learning_rate=0.03,num_leaves=31,
                            min_child_samples=20,n_jobs=8,random_state=sd,verbose=-1,
                            subsample=0.8,subsample_freq=1,colsample_bytree=0.8)
        m.fit(Xtr,Ytr/np.maximum(Ttr,1e-6))
        preds.append(m.predict(X[va])*np.maximum(tva,1e-6))
    P=np.mean(preds,0)
    print("fold%d consistent-ratio MAE %.3f (inc %.3f) | rho(model err, inc err) %+.3f"%(
        f,np.abs(P-yv).mean(),np.abs(base-yv).mean(),
        np.corrcoef(P-yv,base-yv)[0,1]),flush=True)
    for w in WS:
        c=P-(P.mean()-base.mean()); t=(1-w)*base+w*c
        res.setdefault(w,[]).append(wm(base,yv)-wm(t,yv))
print("\n=== deployable+consistent ratio structure ===")
ok=None
for w in WS:
    g=res[w]; mn=min(g)
    print("w=%.2f mean %+.5f min %+.5f  %s"%(w,np.mean(g),mn,[round(x,5) for x in g]))
    if mn>0 and (ok is None or mn>ok[1]): ok=(w,mn,float(np.mean(g)))
print("QUALIFIED:",ok)
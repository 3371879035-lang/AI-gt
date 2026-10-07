"""Different target parameterisations for iron (log/sqrt/ratio) with LGBM; check blend gain vs incumbent."""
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
TF={
 "identity": (lambda v: v, lambda v: v),
 "log":      (lambda v: np.log(v), np.exp),
 "sqrt":     (lambda v: np.sqrt(v), lambda v: v**2),
 "inv":      (lambda v: 1.0/v, lambda v: 1.0/np.maximum(v,1e-6)),
 "ratio_t":  (lambda v: v/np.maximum(Y[:,1],1e-6), None),   # iron/time ratio (handled specially)
}
for name,(fwd,inv) in TF.items():
    gains=[]; maes=[]
    for f in range(3):
        va=folds["dev%d_idx"%f]; yv=folds["dev%d_y"%f][:,0]; base=folds["dev%d_base"%f][:,0]
        others=np.concatenate([folds["dev%d_idx"%g] for g in range(3) if g!=f])
        if name=="ratio_t":
            tgt=Y[others,0]/np.maximum(Y[others,1],1e-6)
            tY=Y[va,1]
        else:
            tgt=fwd(Y[others,0]); tY=None
        m=lgb.LGBMRegressor(objective='regression_l1',n_estimators=800,learning_rate=0.03,num_leaves=31,
                            min_child_samples=20,n_jobs=8,random_state=7,verbose=-1)
        m.fit(X[others],tgt); pr=m.predict(X[va])
        pred=inv(pr) if name!="ratio_t" else pr*np.maximum(tY,1e-6)
        wm_i=wm(base,yv); wm_c=wm(pred,yv)
        c=pred-(pred.mean()-base.mean())
        bg=max(wm_i-wm((1-w)*base+w*c,yv) for w in (0.1,0.2,0.3,0.5,0.8))
        gains.append(bg); maes.append(float(np.abs(pred-yv).mean()))
        print("%-9s fold%d: MAE %.3f (inc %.3f) WMAPE %.5f (inc %.5f) gain %+.5f"%(name,f,np.abs(pred-yv).mean(),np.abs(base-yv).mean(),wm_c,wm_i,bg),flush=True)
    print("SUMMARY %-9s mean_gain %+.5f min %+.5f  MAE %s"%(name,np.mean(gains),np.min(gains),np.round(maes,2)),flush=True)
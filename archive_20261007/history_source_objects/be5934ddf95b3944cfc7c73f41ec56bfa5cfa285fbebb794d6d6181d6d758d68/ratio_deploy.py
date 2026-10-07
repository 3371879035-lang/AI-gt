"""HONEST deployable version: denominator = PREDICTED time column (not truth)."""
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
seeds=[7,17,27]
WS=[0.05,0.10,0.15,0.20,0.30]
res={}
for f in range(3):
    va=folds["dev%d_idx"%f]; yv=folds["dev%d_y"%f][:,0]
    base=folds["dev%d_base"%f][:,0]; tv_pred=folds["dev%d_base"%f][:,1]      # PREDICTED time (deployable)
    others=np.concatenate([folds["dev%d_idx"%g] for g in range(3) if g!=f])
    preds=[]
    for sd in seeds:
        m=lgb.LGBMRegressor(objective='regression_l1',n_estimators=800,learning_rate=0.03,num_leaves=31,
                            min_child_samples=20,n_jobs=8,random_state=sd,verbose=-1,
                            subsample=0.8,subsample_freq=1,colsample_bytree=0.8)
        m.fit(X[others],Y[others,0]/np.maximum(Y[others,1],1e-6))       # target uses TRAIN labels (allowed)
        preds.append(m.predict(X[va])*np.maximum(tv_pred,1e-6))         # denominator = predicted time
    P=np.mean(preds,0)
    print("fold%d ratio(pred-denom) MAE %.3f (inc %.3f)"%(f,np.abs(P-yv).mean(),np.abs(base-yv).mean()),flush=True)
    for w in WS:
        c=P-(P.mean()-base.mean()); t=(1-w)*base+w*c
        res.setdefault(w,[]).append(wm(base,yv)-wm(t,yv))
print("\n=== deployable weight robustness ===")
best=None
for w in WS:
    g=res[w]; mn=min(g); mean=float(np.mean(g))
    print("w=%.2f mean %+.5f min %+.5f  %s"%(w,mean,mn,[round(x,5) for x in g]))
    if mn>0 and (best is None or mn>best[1]): best=(w,mn,mean)
print("BEST deployable:",best)
json.dump({str(k):v for k,v in res.items()},open('/root/autodl-tmp/kit/ratio_deploy.json','w'),indent=1)
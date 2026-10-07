"""Covariate-shift adaptation: density-ratio weighting + transductive proxy validation.
Legit: uses only features (train+test), never labels of test."""
import numpy as np, json, csv
from pathlib import Path
import lightgbm as lgb
D=Path('/root/autodl-tmp/kit/data')
def feats(p):
    with p.open(encoding='utf-8-sig',newline='') as fh:
        r=csv.reader(fh); hdr=next(r); rows=[x for x in r if x]
    return np.array([[float(v) for v in x[1:]] for x in rows])
def labs(p):
    with p.open(encoding='utf-8-sig',newline='') as fh:
        r=csv.DictReader(fh); return np.array([[float(x['tap_iron']),float(x['tap_time_len'])] for x in r])
X=feats(D/'train_features.csv'); Y=labs(D/'train_samples.csv'); XE=feats(D/'test_features.csv')
z=np.load(str(D/'yardstick.npz')); folds={k:z[k] for k in z.files}
def wm(p,y): return float(np.abs(p-y).sum()/np.abs(y).sum())
# 1) domain classifier train vs test
Xa=np.vstack([X,XE]); ya=np.r_[np.zeros(len(X)),np.ones(len(XE))]
clf=lgb.LGBMClassifier(n_estimators=400,learning_rate=0.05,num_leaves=31,min_child_samples=20,
                       n_jobs=8,random_state=7,verbose=-1)
clf.fit(Xa,ya)
p_test=clf.predict_proba(X)[:,1]
w=(p_test/(1-p_test+1e-9)); w=np.clip(w,0.2,5.0); w=w/w.mean()
print("density-ratio weights: min %.2f max %.2f mean %.2f"%(w.min(),w.max(),w.mean()),flush=True)
# how separable are domains?
auc=lgb.LGBMClassifier().fit(Xa,ya)
from sklearn.metrics import roc_auc_score
s=clf.predict_proba(Xa)[:,1]; print("domain-classifier AUC(train-vs-test) = %.3f"%roc_auc_score(ya,s),flush=True)
# 2) 'test-like' proxy = train rows with highest p_test (top 30%)
order=np.argsort(-p_test); proxy=order[:int(0.3*len(X))]
json.dump({"proxy_idx":proxy.tolist(),"weights":w.tolist()},open('/root/autodl-tmp/kit/domain.json','w'))
for tgt,ti in (("iron",0),("time",1)):
    # 3) LOO with and without weighting, evaluate overall + on test-like proxy subset
    for mode in ('plain','weighted'):
        gains=[]; wmc=[]; wmi=[]; prox_gain=[]
        for f in range(3):
            va=folds["dev%d_idx"%f]; yv=folds["dev%d_y"%f][:,ti]; base=folds["dev%d_base"%f][:,ti]
            others=np.concatenate([folds["dev%d_idx"%g] for g in range(3) if g!=f])
            m=lgb.LGBMRegressor(objective='regression_l1',n_estimators=800,learning_rate=0.03,num_leaves=31,
                                min_child_samples=20,n_jobs=8,random_state=7,verbose=-1)
            if mode=='plain': m.fit(X[others],Y[others,ti])
            else: m.fit(X[others],Y[others,ti],sample_weight=w[others])
            pr=m.predict(X[va]); c=pr-(pr.mean()-base.mean())
            gains.append(max(wm(base,yv)-wm((1-ww)*base+ww*c,yv) for ww in (0.05,0.1,0.2,0.3,0.5,0.8)))
            wmc.append(wm(pr,yv)); wmi.append(wm(base,yv))
            mask=np.isin(va,proxy)
            if mask.sum()>20:
                prox_gain.append(wm(base[mask],yv[mask])-wm(pr[mask],yv[mask]))
        print("%s %-8s cand WMAPE %s | inc %s | blend gain mean %+.5f min %+.5f | test-like MAE delta %s"%(
            tgt,mode,[round(x,5) for x in wmc],[round(x,5) for x in wmi],np.mean(gains),np.min(gains),
            [round(x,3) for x in prox_gain]),flush=True)
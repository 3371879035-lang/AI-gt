import numpy as np, csv
from pathlib import Path
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
D=Path('/root/autodl-tmp/kit/data')
def feats(p):
    with p.open(encoding='utf-8-sig',newline='') as fh:
        r=csv.reader(fh); hdr=next(r); rows=[x for x in r if x]
    return np.array([[float(v) for v in x[1:]] for x in rows])
X=feats(D/'train_features.csv'); XE=feats(D/'test_features.csv')
Xa=np.vstack([X,XE]); ya=np.r_[np.zeros(len(X)),np.ones(len(XE))]
skf=StratifiedKFold(5,shuffle=True,random_state=0); aucs=[]
for tr,te in skf.split(Xa,ya):
    m=lgb.LGBMClassifier(n_estimators=200,learning_rate=0.05,num_leaves=15,min_child_samples=30,n_jobs=8,random_state=0,verbose=-1)
    m.fit(Xa[tr],ya[tr]); aucs.append(roc_auc_score(ya[te],m.predict_proba(Xa[te])[:,1]))
print("domain classifier 5-fold CV AUC = %.3f  (0.5 = no shift, 1.0 = perfectly separable)"%np.mean(aucs))
for seed in (1,2):
    skf=StratifiedKFold(5,shuffle=True,random_state=seed); a2=[]
    for tr,te in skf.split(Xa,ya):
        m=lgb.LGBMClassifier(n_estimators=200,learning_rate=0.05,num_leaves=15,min_child_samples=30,n_jobs=8,random_state=seed,verbose=-1)
        m.fit(Xa[tr],ya[tr]); a2.append(roc_auc_score(ya[te],m.predict_proba(Xa[te])[:,1]))
    print("  seed %d CV AUC = %.3f"%(seed,np.mean(a2)))
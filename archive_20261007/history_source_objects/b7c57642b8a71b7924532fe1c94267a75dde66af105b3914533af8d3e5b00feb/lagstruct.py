"""Order/lag structure: use neighbouring rows (prev/next in file order, per spout) as extra features."""
import numpy as np, json, time
from pathlib import Path
D=Path('/root/autodl-tmp/kit/data')
def load():
    import csv
    def feats(p, want_ids=False):
        with p.open(encoding='utf-8-sig',newline='') as fh:
            r=csv.reader(fh); hdr=next(r); rows=[x for x in r if x]
        if want_ids: return np.array([x[0] for x in rows]), np.array([[float(v) for v in x[1:]] for x in rows])
        return np.array([[float(v) for v in x[1:]] for x in rows])
    def labs(p):
        with p.open(encoding='utf-8-sig',newline='') as fh:
            r=csv.DictReader(fh); return np.array([[float(x['tap_iron']),float(x['tap_time_len'])] for x in r])
    return feats(D/'train_features.csv'),labs(D/'train_samples.csv'),feats(D/'test_features.csv')
X,Y,XE=load()
z=np.load(str(D/'yardstick.npz')); folds={k:z[k] for k in z.files}
spout=X[:,-1]
def lagfeat(M, spans=(1,2,3), win=(5,15)):
    n=len(M); F=[]
    for s in spans:
        prev=np.vstack([np.full((s,M.shape[1]),np.nan),M[:-s]]) if s else M
        nxt=np.vstack([M[s:],np.full((s,M.shape[1]),np.nan)])
        F += [prev,nxt]
    for w in win:
        # rolling mean over the previous w rows (all rows, order = file order)
        cs=np.cumsum(np.vstack([np.zeros((1,M.shape[1])),M]),0)
        rm=np.full_like(M,np.nan)
        for i in range(n):
            lo=max(0,i-w); rm[i]=(cs[i]-cs[lo])/max(1,i-lo)
        F.append(rm)
    return np.hstack(F)
import lightgbm as lgb
for tgt,ti in (("iron",0),("time",1)):
    gains=[]; wmc=[]; wmi=[]
    for f in range(3):
        va=folds["dev%d_idx"%f]; yv=folds["dev%d_y"%f][:,ti]; base=folds["dev%d_base"%f][:,ti]
        others=np.concatenate([folds["dev%d_idx"%g] for g in range(3) if g!=f])
        XL=lagfeat(X); 
        Xtr=np.hstack([X[others],XL[others]]); Xva=np.hstack([X[va],XL[va]])
        m=lgb.LGBMRegressor(objective='regression_l1',n_estimators=800,learning_rate=0.03,num_leaves=31,
                            min_child_samples=20,n_jobs=8,random_state=7,verbose=-1)
        m.fit(Xtr,Y[others,ti]); pr=m.predict(Xva)
        wm_c=float(np.abs(pr-yv).sum()/np.abs(yv).sum()); wm_i=float(np.abs(base-yv).sum()/np.abs(yv).sum())
        c=pr-(pr.mean()-base.mean())
        bg=max(wm_i-float(np.abs((1-w)*base+w*c-yv).sum()/np.abs(yv).sum()) for w in (0.1,0.2,0.3,0.5,0.8,1.0))
        gains.append(bg); wmc.append(wm_c); wmi.append(wm_i)
        print("%s fold%d: lag-model WMAPE %.5f (inc %.5f) gain %+.5f MAE %.3f (inc %.3f)"%(
            tgt,f,wm_c,wm_i,bg,float(np.abs(pr-yv).mean()),float(np.abs(base-yv).mean())),flush=True)
    print("SUMMARY %s mean_gain %+.5f min %+.5f"%(tgt,np.mean(gains),np.min(gains)),flush=True)
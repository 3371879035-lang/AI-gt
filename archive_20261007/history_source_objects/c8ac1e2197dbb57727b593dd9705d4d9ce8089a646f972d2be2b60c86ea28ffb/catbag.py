"""Codex-style bagged CatBoost for iron: 32 bags x 80% rows, trimmed mean (0.06..0.94)."""
import numpy as np, json, time, csv
from pathlib import Path
from catboost import CatBoostRegressor
D=Path('/root/autodl-tmp/kit/data')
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
BAGS=32; FRAC=0.8; QL,QU=0.06,0.94
PAR=dict(iterations=700,depth=3,learning_rate=0.035,l2_leaf_reg=10,loss_function='MAE',
         verbose=0,thread_count=6,allow_writing_files=False)
res={}
for f in range(3):
    va=folds["dev%d_idx"%f]; yv=folds["dev%d_y"%f][:,0]; base=folds["dev%d_base"%f][:,0]
    others=np.concatenate([folds["dev%d_idx"%g] for g in range(3) if g!=f])
    t0=time.time(); P=[]
    for b in range(BAGS):
        rng=np.random.default_rng(600+f*100+b)
        idx=rng.choice(others,size=int(len(others)*FRAC),replace=False)
        m=CatBoostRegressor(random_seed=1000+b,**PAR); m.fit(X[idx],Y[idx,0]); P.append(m.predict(X[va]))
    P=np.stack(P)
    lo=np.quantile(P,QL,axis=0); hi=np.quantile(P,QU,axis=0)
    Ptr=np.clip(P,lo,hi); trim=Ptr.mean(0); plain=P.mean(0)
    for nm,pr in (('bagged_trim',trim),('bagged_plain',plain)):
        c=pr-(pr.mean()-base.mean())
        g=[wm(base,yv)-wm((1-w)*base+w*c,yv) for w in (0.05,0.1,0.2,0.3,0.5)]
        res.setdefault(nm,[]).append(max(g))
        print("fold%d %s: MAE %.3f (inc %.3f) best_gain %+.5f [%.0fs]"%(f,nm,np.abs(pr-yv).mean(),np.abs(base-yv).mean(),max(g),time.time()-t0),flush=True)
print("\n=== summary ===")
for nm,v in res.items(): print("%s: gains %s mean %+.5f min %+.5f"%(nm,[round(x,5) for x in v],np.mean(v),np.min(v)))
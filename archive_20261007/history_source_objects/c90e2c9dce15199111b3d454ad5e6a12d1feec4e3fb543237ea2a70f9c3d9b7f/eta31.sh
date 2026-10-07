#!/bin/bash
cd /root/autodl-tmp/kit
PY=/root/miniconda3/bin/python
cat > blend3.py <<'PYEOF'
import numpy as np, csv, time
from pathlib import Path
D=Path('/root/autodl-tmp/kit/data')
def feats(p,sp):
    with open(p,encoding='utf-8-sig',newline='') as fh:
        r=csv.reader(fh); next(r); rows=[x for x in r if x]
    A=np.array([[float(v) for v in x[1:]] for x in rows])
    with open(sp,encoding='utf-8-sig',newline='') as fh:
        rr=list(csv.DictReader(fh))
    return np.hstack([A,np.array([[float(x['spout_no'])] for x in rr])])
X=feats(D/'train_features.csv',D/'train_samples.csv')
with (D/'train_samples.csv').open(encoding='utf-8-sig',newline='') as fh:
    Y=np.array([[float(r['tap_iron']),float(r['tap_time_len'])] for r in csv.DictReader(fh)])
z=np.load(D/'yardstick.npz'); folds={k:z[k] for k in z.files}
def wm(p,y): return float(np.abs(p-y).sum()/np.abs(y).sum())
def eng(X,kind):
    out=[X]
    if kind in ('+ratio','+all'): out.append((X[:,3]/np.maximum(60*X[:,0],1e-6))[:,None])
    if kind=='+all': out += [(X[:,11]-X[:,8])[:,None],(X[:,15]-X[:,13])[:,None]]
    return np.hstack(out)
from catboost import CatBoostRegressor
import lightgbm as lgb
oof={'cat':[], 'lgb':[]}
for f in range(3):
    va=folds['dev%d_idx'%f]; tr=np.concatenate([folds['dev%d_idx'%g] for g in range(3) if g!=f])
    t0=time.time()
    m=CatBoostRegressor(iterations=700,depth=4,learning_rate=0.04,l2_leaf_reg=6,loss_function='MAE',random_seed=11,thread_count=8,verbose=0,allow_writing_files=False)
    m.fit(eng(X[tr],'+ratio'),Y[tr,0]); pc=m.predict(eng(X[va],'+ratio')); oof['cat'].append(pc)
    m2=lgb.LGBMRegressor(objective='regression_l1',n_estimators=800,learning_rate=0.03,num_leaves=31,min_child_samples=20,
                         subsample=0.85,subsample_freq=1,colsample_bytree=0.8,n_jobs=8,random_state=22,verbose=-1)
    m2.fit(eng(X[tr],'+all'),Y[tr,0]); pl=m2.predict(eng(X[va],'+all')); oof['lgb'].append(pl)
    print("fold%d cat/lgb done %.0fs"%(f,time.time()-t0),flush=True)
np.save('oof_cat_iron.npy',np.array([np.array(oof['cat'][f]) for f in range(3)],dtype=object),allow_pickle=True)
np.save('oof_lgb_iron.npy',np.array([np.array(oof['lgb'][f]) for f in range(3)],dtype=object),allow_pickle=True)
base=[folds['dev%d_base'%f][:,0] for f in range(3)]; yv=[folds['dev%d_y'%f][:,0] for f in range(3)]
inc=[wm(base[f],yv[f]) for f in range(3)]
comp={
 'F2':[np.load('fttsv_iron_f%d.npy'%f)[:,0] for f in range(3)],
 'F8':[np.load('fttsv8_iron_f%d.npy'%f)[:,0] for f in range(3)],
 'C' :[np.array(oof['cat'][f]) for f in range(3)],
 'L' :[np.array(oof['lgb'][f]) for f in range(3)],
}
def shifted(p,b): return p-(p.mean()-b.mean())
# 单家族基线
print("\n== single components (max-min over w in 0.02..0.10) ==")
for k,v in comp.items():
    best=max(((min(inc[f]-wm((1-w)*base[f]+w*shifted(v[f],base[f]),yv[f]) for f in range(3)),
               np.mean([inc[f]-wm((1-w)*base[f]+w*shifted(v[f],base[f]),yv[f]) for f in range(3)]),w) for w in (0.02,0.04,0.06,0.08,0.10)))
    print("  %s: min %+.5f mean %+.5f (w=%.2f)"%(k,best[0],best[1],best[2]))
# 网格: 4家族权重, 步长0.02, 总和<=0.12
print("\n== grid search (step .02, sum<=0.12) top8 by min-fold ==",flush=True)
res=[]
import itertools
for wF2,wF8,wC,wL in itertools.product(np.arange(0,0.081,0.02),repeat=4):
    tot=wF2+wF8+wC+wL
    if tot<=0 or tot>0.1201: continue
    gs=[]
    for f in range(3):
        p=base[f]+wF2*shifted(comp['F2'][f],base[f])+wF8*shifted(comp['F8'][f],base[f])+wC*shifted(comp['C'][f],base[f])+wL*shifted(comp['L'][f],base[f])
        gs.append(inc[f]-wm(p,yv[f]))
    res.append((min(gs),float(np.mean(gs)),tot,wF2,wF8,wC,wL))
res.sort(reverse=True)
for r in res[:8]:
    print("  min %+.5f mean %+.5f | wF2=%.2f wF8=%.2f wC=%.2f wL=%.2f (sum %.2f)"%r)
PYEOF
$PY -u blend3.py 2>&1 | tail -30
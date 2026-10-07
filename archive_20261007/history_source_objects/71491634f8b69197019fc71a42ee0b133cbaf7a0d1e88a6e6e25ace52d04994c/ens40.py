"""Ensemble vs ensemble: 40 diverse members per fold/target (LGBM variants + CatBoost + spline-Ridge + MLP),
then median / trimmed-mean aggregation, compared against the incumbent columns."""
import os,sys,json,csv,time
import numpy as np
from pathlib import Path
D=Path('/root/autodl-tmp/kit/data')
def feats(p,sp=None):
    with p.open(encoding='utf-8-sig',newline='') as fh:
        r=csv.reader(fh); hdr=next(r); rows=[x for x in r if x]
    A=np.array([[float(v) for v in x[1:]] for x in rows])
    if sp is not None:
        with sp.open(encoding='utf-8-sig',newline='') as fh:
            rr=csv.DictReader(fh); A=np.hstack([A,np.array([[float(x['spout_no'])] for x in rr])])
    return A
X=feats(D/'train_features.csv',D/'train_samples.csv')
with (D/'train_samples.csv').open(encoding='utf-8-sig',newline='') as fh:
    Y=np.array([[float(r['tap_iron']),float(r['tap_time_len'])] for r in csv.DictReader(fh)])
z=np.load(str(D/'yardstick.npz')); folds={k:z[k] for k in z.files}
def wm(p,y): return float(np.abs(p-y).sum()/np.abs(y).sum())
import lightgbm as lgb
from sklearn.linear_model import Ridge
from sklearn.preprocessing import SplineTransformer
rng=np.random.default_rng(0)
def make_members(n=40):
    ms=[]
    for i in range(n):
        k=rng.integers(0,4)
        if k==0:
            ms.append(('lgbm',dict(objective='regression_l1',n_estimators=int(rng.integers(300,1201)),learning_rate=float(rng.choice([0.02,0.03,0.05])),
                       num_leaves=int(rng.choice([15,31,63])),min_child_samples=int(rng.choice([10,20,40])),
                       subsample=float(rng.choice([0.7,0.85,1.0])),subsample_freq=1,colsample_bytree=float(rng.choice([0.6,0.8,1.0])),
                       reg_lambda=float(rng.choice([0,1,5])),random_state=int(1000+i),n_jobs=4,verbose=-1)))
        elif k==1:
            ms.append(('lgbm_huber',dict(objective='huber',alpha=float(rng.choice([1,3,6])),n_estimators=int(rng.integers(300,901)),
                       learning_rate=0.04,num_leaves=int(rng.choice([15,31])),random_state=int(2000+i),n_jobs=4,verbose=-1)))
        elif k==2:
            ms.append(('ridge_spline',dict(n_knots=int(rng.choice([4,6,8])),alpha=float(rng.choice([0.5,3,10,30])),seed=int(i))))
        else:
            ms.append(('cat',dict(iterations=int(rng.integers(400,901)),depth=int(rng.choice([3,4,5])),learning_rate=0.04,
                       l2_leaf_reg=float(rng.choice([3,6,12])),loss_function='MAE',verbose=0,thread_count=4,random_seed=int(3000+i),allow_writing_files=False)))
    return ms
def fit_predict(kind,par,Xtr,ytr,Xva):
    if kind.startswith('lgbm'):
        m=lgb.LGBMRegressor(**par).fit(Xtr,ytr); return m.predict(Xva)
    if kind=='cat':
        from catboost import CatBoostRegressor
        m=CatBoostRegressor(**par).fit(Xtr,ytr); return m.predict(Xva)
    if kind=='ridge_spline':
        st=SplineTransformer(n_knots=par['n_knots'],degree=3,include_bias=False)
        A=st.fit_transform(Xtr); B=st.transform(Xva)
        m=Ridge(alpha=par['alpha']).fit(A,ytr); return m.predict(B)
    raise ValueError(kind)
MEMBERS={f:make_members(40) for f in range(3)}
res={}
for f in range(3):
    va=folds['dev%d_idx'%f]; Yva=folds['dev%d_y'%f]; BASE=folds['dev%d_base'%f]
    tr=np.concatenate([folds['dev%d_idx'%g] for g in range(3) if g!=f])
    for ti,tname in ((0,'iron'),(1,'time')):
        t0=time.time(); preds=[]
        for kind,par in MEMBERS[f]:
            try: preds.append(fit_predict(kind,par,X[tr],Y[tr,ti],X[va]))
            except Exception as e: pass
        P=np.stack(preds)
        ens={'median':np.median(P,0),'trimmed':np.sort(P,0)[4:-4].mean(0) if len(P)>12 else P.mean(0),'mean':P.mean(0)}
        base=BASE[:,ti]; yv=Yva[:,ti]
        for nm,p in ens.items():
            c=p-(p.mean()-base.mean())
            gain=max(wm(base,yv)-wm((1-w)*base+w*c,yv) for w in (0.05,0.1,0.2,0.3,0.5,0.8,1.0))
            res.setdefault(tname+'_'+nm,[]).append({'mae':float(np.abs(p-yv).mean()),'wmape':wm(p,yv),
                'inc_wmape':wm(base,yv),'inc_mae':float(np.abs(base-yv).mean()),'gain':gain})
        print("fold%d %s: ensemble median MAE %.3f (inc %.3f) | trimmed %.3f | mean %.3f [%d members, %.0fs]"%(
            f,tname,np.abs(ens['median']-yv).mean(),np.abs(base-yv).mean(),np.abs(ens['trimmed']-yv).mean(),np.abs(ens['mean']-yv).mean(),
            len(P),time.time()-t0),flush=True)
print("\n=== SUMMARY (3 folds) ===")
for k,v in res.items():
    print("  %-14s mean MAE %.3f (inc %.3f) | mean WMAPE %.5f (inc %.5f) | best-blend gain mean %+.5f min %+.5f"%(
        k,np.mean([x['mae'] for x in v]),np.mean([x['inc_mae'] for x in v]),
        np.mean([x['wmape'] for x in v]),np.mean([x['inc_wmape'] for x in v]),
        np.mean([x['gain'] for x in v]),np.min([x['gain'] for x in v])))
json.dump({k:v for k,v in res.items()},open('/root/autodl-tmp/kit/ensemble40.json','w'),indent=1)
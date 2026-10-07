"""Train codex's V20Y iron pipeline FROM SCRATCH on the official data (LOO by dev fold).
Uses their own source modules (v16_pipeline, v17_pipeline). No external weights/data."""
import sys,os,json,csv,time
import numpy as np, pandas as pd
sys.path.insert(0,'/root/autodl-tmp/kit/t2src')
D='/root/autodl-tmp/kit/data'
from v16_pipeline import IMQJointBasis, fit_pipeline, predict_pipeline
from v17_pipeline import fit_v17, predict_v17, BaggedJointIMQ
from catboost import CatBoostRegressor
# ---- load official data into a frame like codex's d (features + targets)
def load():
    a=pd.read_csv(D+'/train_samples.csv'); b=pd.read_csv(D+'/train_features.csv')
    df=b.merge(a,on='sample_id')
    return df
d=load()
FEATS=[c for c in d.columns if c not in ('sample_id','tap_iron','tap_time_len')]
print("features(%d): %s"%(len(FEATS),FEATS[:6]))
UC=FEATS  # codex uses a curated UC list; we use all features as the approximation
z=np.load(D+'/yardstick.npz'); folds={k:z[k] for k in z.files}
def wm(p,y): return float(np.abs(p-y).sum()/np.abs(y).sum())
res=[]
for f in range(3):
    va=folds['dev%d_idx'%f]; base=folds['dev%d_base'%f][:,0]; yv=folds['dev%d_y'%f][:,0]
    tr=np.setdiff1d(np.arange(len(d)),va)
    t0=time.time()
    dt=d.iloc[tr].copy()
    try:
        v17=fit_v17(dt)
        parts=predict_v17(v17,d,True); V17=parts['V17']; V16=parts['V16']
        old_latent=2*V17[:,0]-V16[:,0]
        lat=np.exp(dt['tap_iron'].to_numpy()-0.35*dt['tap_time_len'].to_numpy())
        cats=[]
        for sd in (42,137,271):
            m=CatBoostRegressor(iterations=700,depth=3,learning_rate=0.035,l2_leaf_reg=10,loss_function='MAE',
                                random_seed=sd,thread_count=8,verbose=False,allow_writing_files=False).fit(dt[UC],lat)
            cats.append(m.predict(d[UC]))
        new_latent=np.mean(cats,axis=0)
        e=V17.copy(); e[:,0]+=1.5*(0.5*(new_latent-old_latent)+0.1*(new_latent-V17[:,0]))
        a=e.copy(); a[:,0]=e[:,0]+0.15*(new_latent*e[:,1]**0.35-new_latent)
        pr=a[va,0]
        c=pr-(pr.mean()-base.mean())
        gain=max(wm(base,yv)-wm((1-w)*base+w*c,yv) for w in (0.05,0.1,0.2,0.3,0.5,0.8,1.0))
        print("V20Y-ish fold%d: iron MAE %.3f (inc %.3f) WMAPE %.5f (inc %.5f) blend_gain %+.5f [%.0fs]"%(
            f,np.abs(pr-yv).mean(),np.abs(base-yv).mean(),wm(pr,yv),wm(base,yv),gain,time.time()-t0),flush=True)
        res.append((np.abs(pr-yv).mean(),gain,pr))
    except Exception as e:
        print("fold%d FAIL %s %s"%(f,type(e).__name__,str(e)[:200]),flush=True)
if res:
    print("SUMMARY mean MAE %.3f  mean blend_gain %+.5f"%(np.mean([r[0] for r in res]),np.mean([r[1] for r in res])))
    np.save('/root/autodl-tmp/kit/v20y_ish.npy',np.stack([r[2] for r in res],0))
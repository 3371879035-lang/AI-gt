# -*- coding: utf-8 -*-
"""CatBoost 调参 (MAE 目标) 双目标"""
import numpy as np, pandas as pd, warnings, time, json
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import r2_score
from catboost import CatBoostRegressor
TR=r'D:\AI+钢铁\复赛_train'
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
C=[c for c in d.columns if c not in ('sample_id','tap_iron','tap_time_len')]
X=d[C].values; yI=d.tap_iron.values; yT=d.tap_time_len.values
kf=KFold(5,shuffle=True,random_state=0)
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
cfgs=[(6,1200,0.05,3),(6,2500,0.03,3),(8,2000,0.03,3),(8,3000,0.03,6),(10,2000,0.04,6),(8,2500,0.03,10)]
res={}; t0=time.time()
for tgt,yv in [('iron',yI),('time',yT)]:
    best=None
    for dep,it,lr,l2 in cfgs:
        m=CatBoostRegressor(iterations=it,learning_rate=lr,depth=dep,l2_leaf_reg=l2,loss_function='MAE',
                            verbose=0,thread_count=8,random_seed=0,allow_writing_files=False)
        p=cross_val_predict(m,X,yv,cv=kf,n_jobs=1)
        v=wm(yv,p); r2=r2_score(yv,p)
        if best is None or v<best[0]: best=(v,dep,it,lr,l2,r2)
        print('  [%s] depth=%d it=%d lr=%.2f l2=%d -> WMAPE %.5f (best %.5f) %.0fs'%(tgt,dep,it,lr,l2,v,best[0],time.time()-t0),flush=True)
    res[tgt]=dict(wmape=best[0],depth=best[1],iterations=best[2],lr=best[3],l2=best[4],r2=best[5])
    print('  == %s best WMAPE %.5f R2 %.4f %s'%(tgt,best[0],best[5],best[1:5]),flush=True)
json.dump(res,open(r'D:\AI+钢铁\work\v2_cat_best.json','w'),indent=1); print('DONE',flush=True)

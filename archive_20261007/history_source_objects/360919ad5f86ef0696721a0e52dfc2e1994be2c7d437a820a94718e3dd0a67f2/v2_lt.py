# -*- coding: utf-8 -*-
"""linear_tree 调参搜索 (双目标)"""
import numpy as np, pandas as pd, warnings, time, json
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold, cross_val_predict
import lightgbm as lgb
from sklearn.metrics import r2_score
TR=r'D:\AI+钢铁\复赛_train'
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
C=[c for c in d.columns if c not in ('sample_id','tap_iron','tap_time_len')]
X=d[C].values; yI=d.tap_iron.values; yT=d.tap_time_len.values
kf=KFold(5,shuffle=True,random_state=0)
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
grid=[]
for md in [3,4,5,6]:
    for nl in [15,31,63]:
        for mcs in [10,20,40]:
            grid.append((md,nl,mcs))
print('grid size',len(grid),flush=True)
res={}
t0=time.time()
for tgt,yv in [('iron',yI),('time',yT)]:
    best=None
    for md,nl,mcs in grid:
        m=lgb.LGBMRegressor(objective='l2',n_estimators=1500,learning_rate=0.03,num_leaves=nl,max_depth=md,
                            min_child_samples=mcs,linear_tree=True,subsample=0.8,colsample_bytree=0.8,
                            reg_lambda=1.0,verbose=-1,n_jobs=4,random_state=0)
        p=cross_val_predict(m,X,yv,cv=kf)
        v=wm(yv,p)
        if best is None or v<best[0]: best=(v,md,nl,mcs,r2_score(yv,p))
        print('   [%s] depth=%d leaves=%d mcs=%d -> WMAPE %.5f (best %.5f)  %.0fs'%(tgt,md,nl,mcs,v,best[0],time.time()-t0),flush=True)
    res[tgt]=dict(wmape=best[0],depth=best[1],num_leaves=best[2],min_child_samples=best[3],r2=best[4])
    print('  == %s best: WMAPE %.5f R2 %.4f params %s'%(tgt,best[0],best[4],best[1:4]),flush=True)
json.dump(res,open(r'D:\AI+钢铁\work\v2_lt_best.json','w'),indent=1)
print('DONE',flush=True)

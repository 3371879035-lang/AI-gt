# -*- coding: utf-8 -*-
"""学习曲线诊断: 是否接近噪声底"""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold
import lightgbm as lgb
from catboost import CatBoostRegressor
TR=r'D:\AI+钢铁\复赛_train'
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
C=[c for c in d.columns if c not in ('sample_id','tap_iron','tap_time_len')]
X=d[C].values.astype(float); y=d.tap_iron.values.astype(float)
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
print('--- 学习曲线 (LGBM linear_tree, 目标 iron) ---')
rng=np.random.RandomState(0)
for frac in [0.25,0.5,0.75,1.0]:
    vs=[]
    for rep in range(3):
        idx=rng.choice(len(X),int(len(X)*frac),replace=False)
        Xs,ys=X[idx],y[idx]
        kf=KFold(4,shuffle=True,random_state=rep); p=np.zeros(len(Xs))
        for tr,va in kf.split(Xs):
            m=lgb.LGBMRegressor(objective='l2',n_estimators=1500,learning_rate=0.03,num_leaves=15,max_depth=3,min_child_samples=20,
                                subsample=0.8,colsample_bytree=0.8,linear_tree=True,verbose=-1,n_jobs=8).fit(Xs[tr],ys[tr])
            p[va]=m.predict(Xs[va])
        vs.append(wm(ys,p))
    print('   样本量 %5d (%.0f%%) -> WMAPE %.5f'%(int(len(X)*frac),frac*100,np.mean(vs)),flush=True)
print()
print('--- 模型容量: 更多树/更大集成是否改善 (5折CV) ---')
for nt,nl in [(1500,15),(3000,15),(1500,31),(3000,31),(4000,63)]:
    kf=KFold(5,shuffle=True,random_state=0); p=np.zeros(len(X))
    for tr,va in kf.split(X):
        m=lgb.LGBMRegressor(objective='l2',n_estimators=nt,learning_rate=0.03,num_leaves=nl,max_depth=3,min_child_samples=20,
                            subsample=0.8,colsample_bytree=0.8,linear_tree=True,verbose=-1,n_jobs=8).fit(X[tr],y[tr])
        p[va]=m.predict(X[va])
    print('   n=%d leaves=%d -> %.5f'%(nt,nl,wm(y,p)),flush=True)
print()
print('--- 多seed bagging 效果 (CatBoost depth6 it2500 lr0.03, 5折) ---')
kf=KFold(5,shuffle=True,random_state=0)
for nseed in [1,3,5]:
    p=np.zeros(len(X))
    for tr,va in kf.split(X):
        ps=[CatBoostRegressor(iterations=2000,learning_rate=0.03,depth=6,l2_leaf_reg=3,loss_function='MAE',verbose=0,thread_count=8,random_seed=s,allow_writing_files=False).fit(X[tr],y[tr]).predict(X[va]) for s in range(nseed)]
        p[va]=np.mean(ps,axis=0)
    print('   %d seed -> WMAPE %.5f'%(nseed,wm(y,p)),flush=True)

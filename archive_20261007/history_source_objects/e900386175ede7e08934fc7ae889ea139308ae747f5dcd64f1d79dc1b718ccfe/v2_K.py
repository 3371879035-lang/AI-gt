# -*- coding: utf-8 -*-
"""V2: 核方法 (KernelRidge/SVR/GP) 与 GBM 对比"""
import numpy as np, pandas as pd, warnings, time
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVR
from sklearn.metrics import r2_score
TR=r'D:\AI+钢铁\复赛_train'
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
C=[c for c in d.columns if c not in ('sample_id','tap_iron','tap_time_len')]
X=d[C].values; yI=d.tap_iron.values
kf=KFold(5,shuffle=True,random_state=0)
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
t0=time.time()
print('--- KernelRidge RBF 网格 (目标 iron) ---')
best=None
for g in [0.01,0.03,0.05,0.1]:
    for a in [0.1,1.0,10.0]:
        m=make_pipeline(StandardScaler(),KernelRidge(kernel='rbf',gamma=g,alpha=a))
        p=cross_val_predict(m,X,yI,cv=kf)
        v=wm(yI,p); r2=r2_score(yI,p)
        if best is None or v<best[0]: best=(v,g,a,r2)
        print('   gamma=%.2f alpha=%.1f -> WMAPE %.5f R2 %.4f (%.0fs)'%(g,a,v,r2,time.time()-t0),flush=True)
print('   best %s'%(best,))
print()
print('--- SVR RBF (目标 iron) ---')
for Cv in [10,100]:
    for g in [0.03,0.1]:
        m=make_pipeline(StandardScaler(),SVR(C=Cv,gamma=g,epsilon=0.05))
        p=cross_val_predict(m,X,yI,cv=kf)
        print('   C=%.0f gamma=%.2f -> WMAPE %.5f R2 %.4f (%.0fs)'%(Cv,g,wm(yI,p),r2_score(yI,p),time.time()-t0),flush=True)

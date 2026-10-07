# -*- coding: utf-8 -*-
"""V2: CatBoost 精细调参 (先单折筛选, 再5折确认) + 多种子bagging
   同时对比 GBM + 交叉目标特征"""
import numpy as np, pandas as pd, warnings, time, json, itertools
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold, train_test_split
from catboost import CatBoostRegressor
import lightgbm as lgb
TR=r'D:\AI+钢铁\复赛_train'; W=r'D:\AI+钢铁\work'
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
C=[c for c in d.columns if c not in ('sample_id','tap_iron','tap_time_len')]
X=d[C].values.astype(float); yI=d.tap_iron.values.astype(float); yT=d.tap_time_len.values.astype(float); n=len(X)
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
z=np.load(W+r'\v2_stack_src.npz',allow_pickle=True)
PI=z['PI']; PT=z['PT']
from scipy.optimize import nnls
def stack_oof(P,y,seed=1):
    kf=KFold(5,shuffle=True,random_state=seed); out=np.zeros(n)
    for tr,va in kf.split(X):
        w,_=nnls(np.c_[P[:,tr].T,np.ones(len(tr))],y[tr]); out[va]=np.c_[P[:,va].T,np.ones(len(va))]@w
    return out
sI=stack_oof(PI,yI); sT=stack_oof(PT,yT)
print('基线堆叠: iron %.5f time %.5f'%(wm(yI,sI),wm(yT,sT)),flush=True)
print()
print('--- A) 交叉目标特征: 用另一目标的堆叠预测作为额外输入 ---')
for nm,yv,other in [('iron',yI,sT),('time',yT,sI)]:
    for use in [False,True]:
        kf=KFold(5,shuffle=True,random_state=0); p=np.zeros(n); nv=np.zeros(n)
        for tr,va in kf.split(X):
            A=X[tr] if not use else np.c_[X[tr],other[tr]]
            B=X[va] if not use else np.c_[X[va],other[va]]
            m=lgb.LGBMRegressor(objective='l2',n_estimators=1500,learning_rate=0.03,num_leaves=15,max_depth=3,min_child_samples=20,subsample=0.8,colsample_bytree=0.8,linear_tree=True,verbose=-1,n_jobs=8,random_state=0).fit(A,yv[tr])
            p[va]=m.predict(B); nv[va]=np.median(yv[tr])
        print('   %-5s 加交叉目标=%s -> WMAPE %.5f (常数基线 %.5f)'%(nm,use,wm(yv,p),wm(yv,nv)),flush=True)
print()
print('--- B) CatBoost 精细调参: 单折筛选 (75/25) ---')
itr,iva=train_test_split(np.arange(n),test_size=0.25,random_state=0)
cfgs=[]
for dep,it,lr,rsm,bt in [(6,3000,0.02,0.8,0),(6,3000,0.03,0.8,0),(8,3000,0.02,0.8,0),(6,5000,0.02,0.6,0),
                         (6,3000,0.02,1.0,0.5),(7,3000,0.025,0.8,0.3),(6,4000,0.02,0.8,1.0),(5,4000,0.02,0.8,0)]:
    cfgs.append((dep,it,lr,rsm,bt))
res={}; t0=time.time()
for tgt,yv in [('iron',yI),('time',yT)]:
    best=[]
    for dep,it,lr,rsm,bt in cfgs:
        m=CatBoostRegressor(iterations=it,learning_rate=lr,depth=dep,rsm=rsm,bagging_temperature=bt,loss_function='MAE',
                            verbose=0,thread_count=8,random_seed=0,allow_writing_files=False)
        m.fit(X[itr],yv[itr]); p=m.predict(X[iva]); v=wm(yv[iva],p)
        best.append((v,dep,it,lr,rsm,bt))
        print('   [%s] d=%d it=%d lr=%.3f rsm=%.1f bt=%.1f -> %.5f  (%.0fs)'%(tgt,dep,it,lr,rsm,bt,v,time.time()-t0),flush=True)
    best.sort(); res[tgt]=best[:3]
    print('   == %s top3: %s'%(tgt,[(round(b[0],5),b[1:]) for b in best[:3]]),flush=True)
json.dump(res,open(W+r'\v2_cat2.json','w'),indent=1)
print('DONE',flush=True)

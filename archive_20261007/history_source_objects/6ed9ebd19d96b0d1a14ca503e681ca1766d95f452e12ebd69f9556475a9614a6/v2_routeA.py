# -*- coding: utf-8 -*-
"""路线A: 新结构模型 (CatBoost Lossguide / CatBoost 对数目标 / XGB极浅树 / LGBM dart)"""
import numpy as np, pandas as pd, warnings, time, os
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold
from catboost import CatBoostRegressor
import lightgbm as lgb, xgboost as xgb
TR=r'D:\AI+钢铁\复赛_train'; TE=r'D:\AI+钢铁\复赛_test'; W=r'D:\AI+钢铁\work'
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
tpl=pd.read_csv(TE+r'\result_template(1).csv')
e=tpl[['sample_id']].merge(pd.read_csv(TE+r'\test_samples(1).csv'),on='sample_id').merge(pd.read_csv(TE+r'\test_features(1).csv'),on='sample_id')
C=[c for c in d.columns if c not in ('sample_id','tap_iron','tap_time_len')]
X=d[C].values.astype(float); Xe=e[C].values.astype(float)
yI=d.tap_iron.values.astype(float); yT=d.tap_time_len.values.astype(float); n=len(X)
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
z=np.load(W+r'\v2_bag_src.npz',allow_pickle=True)
mnames=list(z['models']); PI=[a.copy() for a in z['PI']]; PT=[a.copy() for a in z['PT']]
TI=[a.copy() for a in z['TI']]; TT=[a.copy() for a in z['TT']]
print('已有 %d 模型'%len(mnames),flush=True)
splits=list(KFold(5,shuffle=True,random_state=0).split(X))
def LG(s):  return CatBoostRegressor(iterations=1500,learning_rate=0.03,depth=8,grow_policy='Lossguide',max_leaves=64,min_data_in_leaf=20,
                                    l2_leaf_reg=3,loss_function='MAE',verbose=0,thread_count=8,random_seed=s,allow_writing_files=False)
def CLOG(s):return CatBoostRegressor(iterations=1500,learning_rate=0.03,depth=6,l2_leaf_reg=3,loss_function='MAE',verbose=0,thread_count=8,random_seed=s,allow_writing_files=False)
def XS(s):  return xgb.XGBRegressor(objective='reg:absoluteerror',n_estimators=3000,learning_rate=0.01,max_depth=3,subsample=0.8,colsample_bytree=0.8,reg_lambda=1.0,n_jobs=8,random_state=s)
def DART(s):return lgb.LGBMRegressor(boosting_type='dart',objective='l2',n_estimators=800,learning_rate=0.05,num_leaves=31,drop_rate=0.1,verbose=-1,n_jobs=8,random_state=s)
t0=time.time()
NEW=[('cat_lossguide',LG,'id'),('cat_log',CLOG,'log'),('xgb_shallow',XS,'id'),('lgbm_dart',DART,'id')]
for nm,mk,tr_ in NEW:
    oI=np.zeros(n); oT=np.zeros(n)
    for tr,va in splits:
        if tr_=='log':
            oI[va]=np.exp(mk(0).fit(X[tr],np.log(yI[tr])).predict(X[va]))
            oT[va]=np.exp(mk(0).fit(X[tr],np.log(yT[tr])).predict(X[va]))
        else:
            oI[va]=mk(0).fit(X[tr],yI[tr]).predict(X[va]); oT[va]=mk(0).fit(X[tr],yT[tr]).predict(X[va])
    if tr_=='log':
        tI=np.exp(mk(0).fit(X,np.log(yI)).predict(Xe)); tT=np.exp(mk(0).fit(X,np.log(yT)).predict(Xe))
    else:
        tI=mk(0).fit(X,yI).predict(Xe); tT=mk(0).fit(X,yT).predict(Xe)
    mnames.append(nm); PI.append(oI); PT.append(oT); TI.append(tI); TT.append(tT)
    print('  [new] %-13s iron %.5f time %.5f (%.0fs)'%(nm,wm(yI,oI),wm(yT,oT),time.time()-t0),flush=True)
    np.savez(W+r'\v2_routeA_src.npz',models=np.array(mnames),PI=np.array(PI),PT=np.array(PT),TI=np.array(TI),TT=np.array(TT),yI=yI,yT=yT)
PI=np.array(PI); PT=np.array(PT); TI=np.array(TI); TT=np.array(TT)
from scipy.optimize import linprog
def fit_l1(P,y):
    k,m=P.shape; c=np.r_[np.zeros(k+1),np.ones(m)]; Pn=P.T
    A=np.vstack([np.hstack([-Pn,-np.ones((m,1)),-np.eye(m)]),np.hstack([Pn,np.ones((m,1)),-np.eye(m)])])
    r=linprog(c,A_ub=A,b_ub=np.r_[-y,y],bounds=[(0,None)]*k+[(None,None)]+[(0,None)]*m,method='highs')
    return r.x[:k],r.x[k]
def cv_l1(P,y):
    out=np.zeros(n)
    for tr,va in KFold(5,shuffle=True,random_state=1).split(y):
        w,b=fit_l1(P[:,tr],y[tr]); out[va]=P[:,va].T@w+b
    return out
sI=cv_l1(PI,yI); sT=cv_l1(PT,yT)
print('==== 全模型L1堆叠(%d): iron %.5f time %.5f -> %.3f 分'%(len(mnames),wm(yI,sI),wm(yT,sT),100-50*(wm(yI,sI)+wm(yT,sT))),flush=True)
print('DONE-A',flush=True)

# -*- coding: utf-8 -*-
"""V2 集成: 生成各模型 OOF + 测试预测 (保存 npz)"""
import numpy as np, pandas as pd, warnings, time, json, os
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.neighbors import KNeighborsRegressor
import lightgbm as lgb, xgboost as xgb
TR=r'D:\AI+钢铁\复赛_train'; TE=r'D:\AI+钢铁\复赛_test'; W=r'D:\AI+钢铁\work'
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
tpl=pd.read_csv(TE+r'\result_template(1).csv')
e=tpl[['sample_id']].merge(pd.read_csv(TE+r'\test_samples(1).csv'),on='sample_id').merge(pd.read_csv(TE+r'\test_features(1).csv'),on='sample_id')
C=[c for c in d.columns if c not in ('sample_id','tap_iron','tap_time_len')]
X=d[C].values.astype(float); Xe=e[C].values.astype(float)
yI=d.tap_iron.values.astype(float); yT=d.tap_time_len.values.astype(float); n=len(X)
try:
    from catboost import CatBoostRegressor; HAS_CAT=True
except Exception: HAS_CAT=False
print('catboost:',HAS_CAT,flush=True)
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
def mats(seed=0):
    return KFold(5,shuffle=True,random_state=seed), list(KFold(5,shuffle=True,random_state=seed).split(X))
def build(which):
    """返回 (fit函数, 目标变换); 目标变换: 'id' 或 'log' """
    if which=='lgbm_l2':  return lambda: lgb.LGBMRegressor(objective='l2',n_estimators=900,learning_rate=0.03,num_leaves=31,min_child_samples=20,subsample=0.8,colsample_bytree=0.8,reg_lambda=1.0,verbose=-1,n_jobs=4,random_state=0),'id'
    if which=='lgbm_mae': return lambda: lgb.LGBMRegressor(objective='mae',n_estimators=900,learning_rate=0.03,num_leaves=31,min_child_samples=20,subsample=0.8,colsample_bytree=0.8,reg_lambda=1.0,verbose=-1,n_jobs=4,random_state=0),'id'
    if which=='lgbm_huber':return lambda: lgb.LGBMRegressor(objective='huber',alpha=0.9,n_estimators=900,learning_rate=0.03,num_leaves=31,min_child_samples=20,subsample=0.8,colsample_bytree=0.8,verbose=-1,n_jobs=4,random_state=0),'id'
    if which=='lgbm_log': return lambda: lgb.LGBMRegressor(objective='l2',n_estimators=900,learning_rate=0.03,num_leaves=31,min_child_samples=20,subsample=0.8,colsample_bytree=0.8,reg_lambda=1.0,verbose=-1,n_jobs=4,random_state=0),'log'
    if which=='lgbm_log_mae': return lambda: lgb.LGBMRegressor(objective='mae',n_estimators=900,learning_rate=0.03,num_leaves=31,min_child_samples=20,subsample=0.8,colsample_bytree=0.8,verbose=-1,n_jobs=4,random_state=0),'log'
    if which=='xgb':      return lambda: xgb.XGBRegressor(objective='reg:squarederror',n_estimators=800,learning_rate=0.03,max_depth=6,subsample=0.8,colsample_bytree=0.8,reg_lambda=1.0,n_jobs=4,random_state=0),'id'
    if which=='cat':      return lambda: CatBoostRegressor(iterations=1200,learning_rate=0.05,depth=6,loss_function='MAE',verbose=0,thread_count=4,random_seed=0),'id'
    if which=='rf':       return lambda: RandomForestRegressor(n_estimators=500,min_samples_leaf=2,n_jobs=4,random_state=0),'id'
    if which=='et':       return lambda: ExtraTreesRegressor(n_estimators=500,min_samples_leaf=2,n_jobs=4,random_state=0),'id'
    if which=='histgb':   return lambda: HistGradientBoostingRegressor(loss='absolute_error',max_iter=600,learning_rate=0.05,max_leaf_nodes=31,l2_regularization=1.0),'id'
    if which=='mlp':      return lambda: make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(256,128,64),early_stopping=True,n_iter_no_change=25,max_iter=800,learning_rate_init=1e-3,batch_size=128,random_state=0)),'id'
    if which=='knn':      return lambda: make_pipeline(StandardScaler(),KNeighborsRegressor(n_neighbors=10,weights='distance')),'id'
    if which=='ridge':    return lambda: make_pipeline(StandardScaler(),RidgeCV(alphas=np.logspace(-3,3,15))),'id'
    if which=='poly2':    return lambda: make_pipeline(PolynomialFeatures(2,include_bias=False),StandardScaler(),RidgeCV(alphas=np.logspace(-3,4,20))),'log'
    if which=='poly2_id': return lambda: make_pipeline(PolynomialFeatures(2,include_bias=False),StandardScaler(),RidgeCV(alphas=np.logspace(-3,4,20))),'id'
    raise ValueError(which)
MODELS=['lgbm_l2','lgbm_mae','lgbm_huber','lgbm_log','lgbm_log_mae','xgb','cat','rf','et','histgb','mlp','knn','ridge','poly2','poly2_id']
if not HAS_CAT: MODELS.remove('cat')
NF=5
splits=list(KFold(NF,shuffle=True,random_state=0).split(X))
oofI={}; oofT={}; teI={}; teT={}; rep={}
t0=time.time()
for mi,which in enumerate(MODELS):
    mk,trans=build(which)
    oI=np.zeros(n); oT=np.zeros(n)
    for tr,va in splits:
        if trans=='log':
            m=mk().fit(X[tr],np.log(yI[tr])); oI[va]=np.exp(m.predict(X[va]))
            m=mk().fit(X[tr],np.log(yT[tr])); oT[va]=np.exp(m.predict(X[va]))
        else:
            m=mk().fit(X[tr],yI[tr]); oI[va]=m.predict(X[va])
            m=mk().fit(X[tr],yT[tr]); oT[va]=m.predict(X[va])
    mI=mk(); mT=mk()
    if trans=='log':
        tI=np.exp(mI.fit(X,np.log(yI)).predict(Xe)); tT=np.exp(mT.fit(X,np.log(yT)).predict(Xe))
    else:
        tI=mI.fit(X,yI).predict(Xe); tT=mT.fit(X,yT).predict(Xe)
    oofI[which]=oI; oofT[which]=oT; teI[which]=tI; teT[which]=tT
    print('  [%2d/%2d] %-13s OOF WMAPE iron %.5f time %.5f  (%.0fs)'%(mi+1,len(MODELS),which,wm(yI,oI),wm(yT,oT),time.time()-t0),flush=True)
np.savez(W+r'\v2_ens.npz',models=np.array(MODELS),oofI=np.array([oofI[m] for m in MODELS]),oofT=np.array([oofT[m] for m in MODELS]),
         teI=np.array([teI[m] for m in MODELS]),teT=np.array([teT[m] for m in MODELS]),yI=yI,yT=yT,sid=e.sample_id.values)
print('saved',flush=True)

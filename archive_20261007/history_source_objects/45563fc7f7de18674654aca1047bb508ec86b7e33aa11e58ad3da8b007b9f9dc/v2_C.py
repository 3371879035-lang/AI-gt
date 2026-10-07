# -*- coding: utf-8 -*-
"""V2 模型对比 + 首版提交"""
import numpy as np, pandas as pd, warnings, time
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV, LassoCV
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score
import lightgbm as lgb, xgboost as xgb
TR=r'D:\AI+钢铁\复赛_train'; TE=r'D:\AI+钢铁\复赛_test'
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
e=pd.read_csv(TE+r'\test_samples(1).csv').merge(pd.read_csv(TE+r'\test_features(1).csv'),on='sample_id')
C=[c for c in d.columns if c not in ('sample_id','tap_iron','tap_time_len')]
X=d[C].values.astype(float); Xe=e[C].values.astype(float)
yI=d.tap_iron.values; yT=d.tap_time_len.values
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
kf=KFold(5,shuffle=True,random_state=42)
mods={
 'ridge'   : make_pipeline(StandardScaler(),RidgeCV(alphas=np.logspace(-3,3,15))),
 'lasso'   : make_pipeline(StandardScaler(),LassoCV(alphas=np.logspace(-3,1,20),max_iter=5000)),
 'knn10'   : make_pipeline(StandardScaler(),KNeighborsRegressor(n_neighbors=10,weights='distance')),
 'rf'      : RandomForestRegressor(n_estimators=500,min_samples_leaf=2,n_jobs=-1,random_state=0),
 'et'      : ExtraTreesRegressor(n_estimators=500,min_samples_leaf=2,n_jobs=-1,random_state=0),
 'histgb'  : HistGradientBoostingRegressor(loss='absolute_error',max_iter=600,learning_rate=0.05,max_leaf_nodes=31,l2_regularization=1.0),
 'lgbm'    : lgb.LGBMRegressor(objective='mae',n_estimators=900,learning_rate=0.03,num_leaves=31,min_child_samples=20,subsample=0.8,colsample_bytree=0.8,reg_lambda=1.0,verbose=-1,random_state=0,n_jobs=4),
 'lgbm_l2' : lgb.LGBMRegressor(objective='l2',n_estimators=900,learning_rate=0.03,num_leaves=31,min_child_samples=20,subsample=0.8,colsample_bytree=0.8,reg_lambda=1.0,verbose=-1,random_state=0,n_jobs=4),
 'xgb'     : xgb.XGBRegressor(objective='reg:absoluteerror',n_estimators=700,learning_rate=0.03,max_depth=6,subsample=0.8,colsample_bytree=0.8,reg_lambda=1.0,n_jobs=4,random_state=0),
 'mlp'     : make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(128,64),early_stopping=True,n_iter_no_change=20,max_iter=600,random_state=0)),
}
R={}
t0=time.time()
for nm,m in mods.items():
    pi=cross_val_predict(m,X,yI,cv=kf); pt=cross_val_predict(m,X,yT,cv=kf)
    R[nm]=(wm(yI,pi),wm(yT,pt),r2_score(yI,pi),r2_score(yT,pt))
    print('  %-8s iron WMAPE %.4f (R2 %.4f) | time WMAPE %.4f (R2 %.4f) | 估计分 %.2f  [%.0fs]'%(nm,R[nm][0],R[nm][2],R[nm][1],R[nm][3],100-50*(R[nm][0]+R[nm][1]),time.time()-t0),flush=True)
print()
best=min(R,key=lambda k:R[k][0]+R[k][1])
print('  单模型最优: %s -> 估计分 %.2f'%(best,100-50*(R[best][0]+R[best][1])))

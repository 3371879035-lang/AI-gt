# -*- coding: utf-8 -*-
"""严格版 B: 多模型族重复嵌套CV + 与"折内中位数"的配对比较 (输出 OOF MAE / WMAPE / Delta Score)"""
import numpy as np, pandas as pd, warnings, time
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, SplineTransformer
from sklearn.linear_model import Ridge, RidgeCV, Lasso, QuantileRegressor, HuberRegressor, SGDRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.neural_network import MLPRegressor
import lightgbm as lgb, xgboost as xgb
R=r'D:\AI+钢铁\复赛数据'
d=pd.read_csv(R+r'\复赛_train\train_samples.csv').merge(pd.read_csv(R+r'\复赛_train\train_features.csv'),on='sample_id')
C=[c for c in d.columns if c not in ('sample_id','tap_iron','tap_time_len')]
X=d[C].values.astype(float); YI=d.tap_iron.values.astype(float); YT=d.tap_time_len.values.astype(float)
def models():
    return {
     'ridge'        : make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2,3,12))),
     'lasso'        : make_pipeline(StandardScaler(), Lasso(alpha=0.5, max_iter=5000)),
     'quantile_lin' : make_pipeline(StandardScaler(), QuantileRegressor(quantile=0.5, alpha=1e-4, solver='highs')),
     'huber'        : make_pipeline(StandardScaler(), HuberRegressor(epsilon=1.35, alpha=1e-3, max_iter=500)),
     'sgd_lad'      : make_pipeline(StandardScaler(), SGDRegressor(loss='epsilon_insensitive', epsilon=0.0, alpha=1e-4, learning_rate='adaptive', eta0=0.01, max_iter=3000, tol=1e-4)),
     'lgbm_mae'     : lgb.LGBMRegressor(objective='mae', n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=30, subsample=0.8, colsample_bytree=0.6, reg_lambda=1.0, verbose=-1),
     'lgbm_deep'    : lgb.LGBMRegressor(objective='mae', n_estimators=600, learning_rate=0.03, num_leaves=63, min_child_samples=5, subsample=0.9, colsample_bytree=0.9, verbose=-1),
     'xgb_mae'      : xgb.XGBRegressor(objective='reg:absoluteerror', n_estimators=400, learning_rate=0.03, max_depth=5, subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0),
     'histgb'       : HistGradientBoostingRegressor(loss='absolute_error', max_iter=400, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0),
     'rf'           : RandomForestRegressor(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=0),
     'et'           : ExtraTreesRegressor(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=0),
     'knn50'        : make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=50)),
     'svr_rbf'      : make_pipeline(StandardScaler(), SVR(C=10.0, gamma='scale', epsilon=0.1)),
     'kernel_ridge' : make_pipeline(StandardScaler(), KernelRidge(kernel='rbf', alpha=1.0, gamma=0.05)),
     'mlp'          : make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64,32), early_stopping=True, n_iter_no_change=15, max_iter=400, random_state=0)),
     'gam_spline'   : make_pipeline(SplineTransformer(n_knots=5, degree=3), StandardScaler(), RidgeCV(alphas=np.logspace(-2,3,12))),
     'poly2_ridge'  : make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(), RidgeCV(alphas=np.logspace(-1,4,12))),
    }
def wmape(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
def run(seed):
    kf=KFold(5, shuffle=True, random_state=seed)
    out={}
    for nm,mdl in models().items():
        oofI=np.zeros(len(X)); oofT=np.zeros(len(X)); nullI=np.zeros(len(X)); nullT=np.zeros(len(X))
        for tr,va in kf.split(X):
            nullI[va]=np.median(YI[tr]); nullT[va]=np.median(YT[tr])
            m=mdl.fit(X[tr],YI[tr]); oofI[va]=m.predict(X[va])
            m=mdl.fit(X[tr],YT[tr]); oofT[va]=m.predict(X[va])
        dI=np.abs(YI-oofI)-np.abs(YI-nullI); dT=np.abs(YT-oofT)-np.abs(YT-nullT)
        dS=100*0.5*(dI.sum()/YI.sum()+dT.sum()/YT.sum())   # >0 表示比中位数差, <0 表示更好
        out[nm]=dict(oofI=oofI,oofT=oofT,nullI=nullI,nullT=nullT,dS=dS,
                     maeI=np.abs(YI-oofI).mean(),maeT=np.abs(YT-oofT).mean(),
                     wI=wmape(YI,oofI),wT=wmape(YT,oofT),
                     maeI0=np.abs(YI-nullI).mean(),maeT0=np.abs(YT-nullT).mean(),
                     wI0=wmape(YI,nullI),wT0=wmape(YT,nullT))
        print('  %-13s OOF  Iron: MAE %7.3f -> %7.3f  WMAPE %.5f -> %.5f | Time: MAE %6.3f -> %6.3f  WMAPE %.5f -> %.5f | dScore %+7.3f'%(
            nm,out[nm]['maeI0'],out[nm]['maeI'],out[nm]['wI0'],out[nm]['wI'],
            out[nm]['maeT0'],out[nm]['maeT'],out[nm]['wT0'],out[nm]['wT'],-out[nm]['dS']))
    return out
t0=time.time()
print('='*150)
print('STEP 4: 17 个模型族 x 5折CV x 3 个随机种子 (OOF 预测; dScore>0 表示比"折内中位数"基线更好)')
print('='*150)
allscores={}
for seed in [0,1,2]:
    print('--- seed=%d ---'%seed)
    r=run(seed)
    for nm,v in r.items(): allscores.setdefault(nm,[]).append(-v['dS'])
print()
print('='*100); print('汇总: 三次重复CV 的 dScore (均值 ± 标准差)')
print('='*100)
rows=sorted(allscores.items(), key=lambda kv:-np.mean(kv[1]))
for nm,v in rows: print('  %-13s dScore = %+7.4f +- %.4f    (3 次: %s)'%(nm,np.mean(v),np.std(v),', '.join('%+.3f'%x for x in v)))
best=rows[0]
print()
print('  最佳模型: %s  dScore=%+.4f'%(best[0],np.mean(best[1])))
print('  用时 %.1f 秒'%(time.time()-t0))

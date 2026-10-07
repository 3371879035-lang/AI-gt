# -*- coding: utf-8 -*-
"""V2 第二轮: 摸清生成规律 (线性? 乘积? 单位?) + 各模型 CV"""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
pd.set_option('display.width',240); pd.set_option('display.max_columns',30)
from sklearn.linear_model import RidgeCV, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import r2_score
import lightgbm as lgb
TR=r'D:\AI+钢铁\复赛_train'; TE=r'D:\AI+钢铁\复赛_test'
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
e=pd.read_csv(TE+r'\test_samples(1).csv').merge(pd.read_csv(TE+r'\test_features(1).csv'),on='sample_id')
C=[c for c in d.columns if c not in ('sample_id','tap_iron','tap_time_len')]
print('--- V2 特征描述 ---'); print(d[C].describe().T.round(4).to_string())
print(); print('--- spout_no ---'); print(d.groupby('spout_no')[['tap_iron','tap_time_len']].agg(['mean','std','count']).round(2).to_string())
print()
X=d[C].values.astype(float); yI=d.tap_iron.values; yT=d.tap_time_len.values
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
kf=KFold(5,shuffle=True,random_state=0)
print('--- 线性模型 (标准化+岭回归) 5折CV ---')
for nm,yv in [('tap_iron',yI),('tap_time_len',yT)]:
    p=cross_val_predict(make_pipeline(StandardScaler(),RidgeCV(alphas=np.logspace(-3,3,15))),X,yv,cv=kf)
    print('   %-12s R2=%.4f  WMAPE=%.4f'%(nm,r2_score(yv,p),wm(yv,p)))
print()
print('--- LightGBM (MAE) 5折CV ---')
for nm,yv in [('tap_iron',yI),('tap_time_len',yT)]:
    p=cross_val_predict(lgb.LGBMRegressor(objective='mae',n_estimators=800,learning_rate=0.03,num_leaves=31,min_child_samples=20,
                                          subsample=0.8,colsample_bytree=0.8,reg_lambda=1.0,verbose=-1,random_state=0,n_jobs=4),X,yv,cv=kf)
    print('   %-12s R2=%.4f  WMAPE=%.4f  (常数基线 WMAPE=%.4f)'%(nm,r2_score(yv,p),wm(yv,p),wm(yv,np.full(len(yv),np.median(yv)))))
print()
print('--- 线性回归系数(标准化, 前12) 与 单变量相关 ---')
Xs=StandardScaler().fit_transform(X)
for nm,yv in [('tap_iron',yI),('tap_time_len',yT)]:
    lr=LinearRegression().fit(Xs,yv); co=pd.Series(lr.coef_,index=C).sort_values(key=abs,ascending=False)
    print('  %s  R2=%.4f  截距=%.2f'%(nm,lr.score(Xs,yv),lr.intercept_))
    print('    '+', '.join('%s=%+.3f'%(k,v) for k,v in co.head(12).items()))
print()
print('--- 幂律/乘积猜测: log(标签) vs log(特征) 线性 R2 ---')
from scipy import stats
best=[]
for c in C:
    for tgt,yn in [('iron',yI),('time',yT)]:
        m=(X[:,C.index(c)]>0)
        if m.sum()>200:
            r=stats.pearsonr(np.log(X[m,C.index(c)]),np.log(yn[m]))[0]
            best.append((abs(r),c,tgt,r))
best.sort(reverse=True)
print('   '+'; '.join('%s~%s r=%.3f'%(t,c,r) for _,c,t,r in best[:8]))

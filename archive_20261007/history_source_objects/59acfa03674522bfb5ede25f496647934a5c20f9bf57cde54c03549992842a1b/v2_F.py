# -*- coding: utf-8 -*-
"""对数目标模型 -> 真实 WMAPE 检验 + 与 GBM 对比 / 混合"""
import numpy as np, pandas as pd, warnings, time
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import RidgeCV, LassoCV
import lightgbm as lgb
from sklearn.metrics import r2_score
TR=r'D:\AI+钢铁\复赛_train'
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
C=[c for c in d.columns if c not in ('sample_id','tap_iron','tap_time_len')]
X=d[C].values; yI=d.tap_iron.values; yT=d.tap_time_len.values
kf=KFold(5,shuffle=True,random_state=0)
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
Xl=np.log(np.clip(X,1e-6,None)); XA=np.hstack([X,Xl])
P2=PolynomialFeatures(2,include_bias=False).fit_transform(XA)
t0=time.time()
print('特征库(poly2 of X,logX): %d 维'%P2.shape[1])
for nm,fn,inv in [('log(iron)','logI',np.exp),('log(time)','logT',np.exp)]:
    yv=np.log(yI) if fn=='logI' else np.log(yT)
    for mdl,mn in [(make_pipeline(StandardScaler(),RidgeCV(alphas=np.logspace(-4,4,25))),'ridge'),
                   (lgb.LGBMRegressor(objective='l2',n_estimators=700,learning_rate=0.03,num_leaves=31,verbose=-1,n_jobs=4,random_state=0),'lgbm')]:
        p=cross_val_predict(mdl,P2,yv,cv=kf)
        pr=inv(p)
        print('   %s + %-6s: log空间R2=%.4f | 真实iron/time WMAPE=%.5f  R2=%.4f (%.0fs)'%(nm,mn,r2_score(yv,p),wm(yI if fn=='logI' else yT,pr),r2_score(yI if fn=='logI' else yT,pr),time.time()-t0),flush=True)
print()
print('--- 组合: GBM(原始) + GBM(poly) + 对数Ridge 加权 (目标 iron) ---')
m1=cross_val_predict(lgb.LGBMRegressor(objective='l2',n_estimators=900,learning_rate=0.03,num_leaves=31,min_child_samples=20,subsample=0.8,colsample_bytree=0.8,verbose=-1,random_state=0,n_jobs=4),X,yI,cv=kf)
m2=cross_val_predict(lgb.LGBMRegressor(objective='l2',n_estimators=700,learning_rate=0.03,num_leaves=31,verbose=-1,n_jobs=4,random_state=0),P2,yI,cv=kf)
m3=np.exp(cross_val_predict(make_pipeline(StandardScaler(),RidgeCV(alphas=np.logspace(-4,4,25))),P2,np.log(yI),cv=kf))
print('   单独: lgbmX %.5f | lgbmP2 %.5f | logRidge %.5f'%(wm(yI,m1),wm(yI,m2),wm(yI,m3)))
best=None
for a in np.arange(0,1.01,0.05):
    for b in np.arange(0,1.01-a+1e-9,0.05):
        c=1-a-b; p=a*m1+b*m2+c*m3; v=wm(yI,p)
        if best is None or v<best[0]: best=(v,a,b,c)
print('   最优混合: lgbmX=%.2f lgbmP2=%.2f logRidge=%.2f -> WMAPE %.5f'%(best[1],best[2],best[3],best[0]))

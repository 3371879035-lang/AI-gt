# -*- coding: utf-8 -*-
"""V2 结构探测: 高阶多项式 / 对数目标 / 残差二阶检验(噪声底)"""
import numpy as np, pandas as pd, warnings, itertools, time
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import RidgeCV, LassoCV, Lasso
import lightgbm as lgb
from sklearn.metrics import r2_score
TR=r'D:\AI+钢铁\复赛_train'
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
C=[c for c in d.columns if c not in ('sample_id','tap_iron','tap_time_len')]
X=d[C].values; yI=d.tap_iron.values; yT=d.tap_time_len.values
kf=KFold(5,shuffle=True,random_state=0)
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
def ev(feats,yv,nm,mdl=None):
    mdl=mdl or make_pipeline(StandardScaler(),RidgeCV(alphas=np.logspace(-4,4,20)))
    p=cross_val_predict(mdl,feats,yv,cv=kf)
    print('   %-34s R2=%.4f  WMAPE=%.4f  (%.0fs)'%(nm,r2_score(yv,p),wm(yv,p),time.time()-t0),flush=True)
    return p
t0=time.time()
print('--- 多项式阶数扫描 (Ridge) ---')
for deg in [2,3]:
    P=PolynomialFeatures(deg,include_bias=False).fit_transform(X)
    print('   特征数 %d'%P.shape[1],end=''); ev(P,yI,'poly%d -> iron'%deg)
print()
print('--- 对数目标 (y=log) 与对数特征 ---')
Xl=np.log(np.clip(X,1e-6,None))
P2=PolynomialFeatures(2,include_bias=False).fit_transform(np.hstack([X,Xl]))
ev(P2,np.log(yI),'poly2(X,logX) -> log(iron)')
print()
print('--- 残差二阶检验: 强模型 OOF 残差是否还有可学结构 ---')
m=lgb.LGBMRegressor(objective='l2',n_estimators=900,learning_rate=0.03,num_leaves=31,min_child_samples=20,subsample=0.8,colsample_bytree=0.8,verbose=-1,random_state=0,n_jobs=4)
p=cross_val_predict(m,X,yI,cv=kf); r=yI-p
print('   一阶 OOF R2=%.4f  残差 std=%.2f'%(r2_score(yI,p),r.std()))
m2=lgb.LGBMRegressor(objective='l2',n_estimators=600,learning_rate=0.03,num_leaves=15,min_child_samples=20,verbose=-1,random_state=0,n_jobs=4)
p2=cross_val_predict(m2,X,r,cv=kf)
print('   用同一批特征预测残差: CV R2=%.4f (接近0=已达噪声底)'%r2_score(r,p2))
print()
print('--- Lasso 选择的多项式项(前15, 目标 iron) ---')
P=PolynomialFeatures(2,include_bias=False).fit_transform(X)
names=PolynomialFeatures(2,include_bias=False).fit(X).get_feature_names_out(C)
sc=StandardScaler().fit(P); Ps=sc.transform(P)
las=Lasso(alpha=0.05,max_iter=20000).fit(Ps,yI)
co=pd.Series(las.coef_,index=names); sel=co[co.abs()>1e-6].sort_values(key=abs,ascending=False)
print('   非零项 %d 个; 前15:'%len(sel)); print('    '+', '.join('%s(%+.2f)'%(k,v/1) for k,v in sel.head(15).items()))
print('   截距 %.2f  训练R2 %.4f'%(las.intercept_,las.score(Ps,yI)))

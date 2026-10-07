# -*- coding: utf-8 -*-
"""V2 公式反推: 特征工程库 + 线性/GBM + 噪声底估计"""
import numpy as np, pandas as pd, warnings, itertools
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import RidgeCV, LassoCV
import lightgbm as lgb
from sklearn.metrics import r2_score
TR=r'D:\AI+钢铁\复赛_train'
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
C=[c for c in d.columns if c not in ('sample_id','tap_iron','tap_time_len')]
X=d[C].values; yI=d.tap_iron.values; yT=d.tap_time_len.values
print('恒等式检查: total ~= upper+lower ?', np.abs(X[:,C.index('total_press_diff')]-X[:,C.index('upper_press_diff')]-X[:,C.index('lower_press_diff')]).max())
print()
print('--- 1) 幂变换后的线性 R2 (单特征) ---')
def lin_r2(f,nm):
    kf=KFold(5,shuffle=True,random_state=0)
    p=cross_val_predict(make_pipeline(StandardScaler(),RidgeCV(alphas=np.logspace(-3,3,15))),f,yI,cv=kf)
    return r2_score(yI,p)
print('  原始特征线性 R2 = %.4f'%lin_r2(X,'x'))
# 对数变换
Xl=np.log(np.clip(X,1e-6,None))
print('  log(特征) 线性 R2 = %.4f'%lin_r2(Xl,'logx'))
# 二次项 + 交互
from sklearn.preprocessing import PolynomialFeatures
Xp=PolynomialFeatures(2,include_bias=False).fit_transform(X)
print('  二次多项式(231项)线性 R2 = %.4f'%lin_r2(Xp,'poly2'))
# 比值库
idx={c:i for i,c in enumerate(C)}
rat=[]; rn=[]
for a,b in itertools.combinations(C,2):
    if np.abs(X[:,idx[b]]).min()>1e-3:
        rat.append(X[:,idx[a]]/X[:,idx[b]]); rn.append('%s/%s'%(a,b))
rat=np.array(rat).T
print('  两两比值(%d项) 线性 R2 = %.4f'%(rat.shape[1],lin_r2(rat,'ratio')))
print('  原始+比值+二次 线性 R2 = %.4f'%lin_r2(np.hstack([X,rat,Xp]),'all'))
print()
print('--- 2) 噪声底: 更大容量模型能否突破 R2=0.93 ---')
kf=KFold(5,shuffle=True,random_state=0)
for nm,mdl in [('lgbm 31叶900树',lgb.LGBMRegressor(objective='l2',n_estimators=900,num_leaves=31,learning_rate=0.03,verbose=-1,n_jobs=4)),
               ('lgbm 255叶2000树',lgb.LGBMRegressor(objective='l2',n_estimators=2000,num_leaves=255,learning_rate=0.02,min_child_samples=5,verbose=-1,n_jobs=4)),
               ('lgbm 多项式特征',lgb.LGBMRegressor(objective='l2',n_estimators=900,num_leaves=31,learning_rate=0.03,verbose=-1,n_jobs=4))]:
    Xin=Xp if 'poly' in nm else X
    p=cross_val_predict(mdl,Xin,yI,cv=kf)
    print('   %-18s CV R2=%.4f  WMAPE=%.4f'%(nm,r2_score(yI,p),np.abs(yI-p).sum()/yI.sum()))
# 训练集内 R2 (过拟合上限)
m=lgb.LGBMRegressor(objective='l2',n_estimators=2000,num_leaves=255,learning_rate=0.02,min_child_samples=5,verbose=-1,n_jobs=4).fit(X,yI)
print('   同模型训练集内 R2=%.4f (若远高于CV R2 说明是噪声而非模型不足)'%r2_score(yI,m.predict(X)))

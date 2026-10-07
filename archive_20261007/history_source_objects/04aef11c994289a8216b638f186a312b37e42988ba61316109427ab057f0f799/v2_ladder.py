# -*- coding: utf-8 -*-
"""能力阶梯: 从"完全不拟合"到"完整流水线", 各自能拿多少分 (V2, 5折CV)"""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import lightgbm as lgb
TR=r'D:\AI+钢铁\复赛_train'; W=r'D:\AI+钢铁\work'
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
C=[c for c in d.columns if c not in ('sample_id','tap_iron','tap_time_len')]
X=d[C].values.astype(float); yI=d.tap_iron.values.astype(float); yT=d.tap_time_len.values.astype(float)
kf=KFold(5,shuffle=True,random_state=0)
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
def sc(wi,wt): return 100-50*(wi+wt)
def cv(cols,tgt):
    j=[C.index(c) for c in cols]
    p=cross_val_predict(LinearRegression(),X[:,j],tgt,cv=kf)
    return wm(tgt,p)
print('='*74); print('能力阶梯 (V2 数据, 5折交叉验证, 综合分 = 100-50*(WMAPE_iron+WMAPE_time))')
print('='*74)
# 0 纯常数(不拟合)
cI,cT=np.median(yI),np.median(yT)
print(' 0) 完全不碰数据: 常数(训练中位数)          iron %.5f time %.5f -> %6.2f 分'%(wm(yI,cI),wm(yT,cT),sc(wm(yI,cI),wm(yT,cT))))
print()
print(' 1) 只看单个特征, 目测一条直线 (y = a + b*x):')
for c in ['oxygen','pig','air_volume','total_press_diff','coal_rate','lower_press_diff']:
    wi=cv([c],yI); wt=cv([c],yT)
    print('    仅 %-17s -> iron %.5f time %.5f -> %6.2f 分'%(c,wi,wt,sc(wi,wt)))
print()
print(' 2) 手工挑 2~4 个最强特征 + 直线:')
for cols in [['oxygen','total_press_diff'],['oxygen','pig','total_press_diff'],
             ['oxygen','pig','air_volume','total_press_diff','coal_rate']]:
    wi=cv(cols,yI); wt=cv(cols,yT)
    print('    %-52s -> %6.2f 分'%('+'.join(cols),sc(wi,wt)))
print()
# 3 全特征线性
pI=cross_val_predict(make_pipeline(StandardScaler(),RidgeCV(alphas=np.logspace(-3,3,15))),X,yI,cv=kf)
pT=cross_val_predict(make_pipeline(StandardScaler(),RidgeCV(alphas=np.logspace(-3,3,15))),X,yT,cv=kf)
print(' 3) 21 特征全用 + 线性回归                    iron %.5f time %.5f -> %6.2f 分'%(wm(yI,pI),wm(yT,pT),sc(wm(yI,pI),wm(yT,pT))))
# 4 单个GBM
gI=cross_val_predict(lgb.LGBMRegressor(objective='l2',n_estimators=900,learning_rate=0.03,num_leaves=31,verbose=-1,n_jobs=8),X,yI,cv=kf)
gT=cross_val_predict(lgb.LGBMRegressor(objective='l2',n_estimators=900,learning_rate=0.03,num_leaves=31,verbose=-1,n_jobs=8),X,yT,cv=kf)
print(' 4) 单个 LightGBM (简单调参)                  iron %.5f time %.5f -> %6.2f 分'%(wm(yI,gI),wm(yT,gT),sc(wm(yI,gI),wm(yT,gT))))
# 5 最终堆叠
z=np.load(W+r'\v2_bag_src.npz',allow_pickle=True); sI=z['sI']; sT=z['sT']
print(' 5) 20模型堆叠+交叉目标(我的最终方案)          iron %.5f time %.5f -> %6.2f 分'%(wm(yI,sI),wm(yT,sT),sc(wm(yI,sI),wm(yT,sT))))
print()
print('='*74); print('对照: 官方排行榜榜首 96.36 / 第20名 96.11')
print('='*74)

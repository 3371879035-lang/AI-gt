# -*- coding: utf-8 -*-
"""V2: 行序/编号是否携带信息 + 深度扫描(交互阶) + OOF分数抽样噪声"""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import r2_score
import lightgbm as lgb
TR=r'D:\AI+钢铁\复赛_train'; TE=r'D:\AI+钢铁\复赛_test'
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
e=pd.read_csv(TE+r'\test_samples(1).csv').merge(pd.read_csv(TE+r'\test_features(1).csv'),on='sample_id')
C=[c for c in d.columns if c not in ('sample_id','tap_iron','tap_time_len')]
yI=d.tap_iron.values; yT=d.tap_time_len.values; n=len(d)
print('--- 1) 行序/编号信息 ---')
row=np.arange(n)
hx=d.sample_id.str.replace('R2S2_TRAIN_','',regex=False).apply(lambda s:int(s,16)).values
print('  行号 vs iron corr=%.4f  time corr=%.4f'%(np.corrcoef(row,yI)[0,1],np.corrcoef(row,yT)[0,1]))
print('  hash值 vs iron corr=%.4f  time corr=%.4f'%(np.corrcoef(hx,yI)[0,1],np.corrcoef(hx,yT)[0,1]))
print('  标签 lag1 自相关(按行): iron %.4f  time %.4f'%(pd.Series(yI).autocorr(1),pd.Series(yT).autocorr(1)))
# 把行号当特征加进去看CV是否改善
X=d[C].values
kf=KFold(5,shuffle=True,random_state=0)
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
base=cross_val_predict(lgb.LGBMRegressor(objective='l2',n_estimators=600,learning_rate=0.05,num_leaves=31,verbose=-1,n_jobs=4),X,yI,cv=kf)
add=cross_val_predict(lgb.LGBMRegressor(objective='l2',n_estimators=600,learning_rate=0.05,num_leaves=31,verbose=-1,n_jobs=4),np.c_[X,row],yI,cv=kf)
print('  加行号特征: iron WMAPE %.5f -> %.5f'%(wm(yI,base),wm(yI,add)))
print()
print('--- 2) 交互阶扫描 (max_depth) ---')
for md in [1,2,3,4,6,10]:
    p=cross_val_predict(lgb.LGBMRegressor(objective='l2',n_estimators=800,learning_rate=0.05,num_leaves=31,max_depth=md,verbose=-1,n_jobs=4),X,yI,cv=kf)
    print('   max_depth=%-2s CV R2=%.4f  WMAPE=%.5f'%(md,r2_score(yI,p),wm(yI,p)),flush=True)
print()
print('--- 3) OOF 分数抽样噪声 (322条自助) ---')
oof=cross_val_predict(lgb.LGBMRegressor(objective='l2',n_estimators=900,learning_rate=0.03,num_leaves=31,verbose=-1,n_jobs=4),X,yI,cv=kf)
oofT=cross_val_predict(lgb.LGBMRegressor(objective='l2',n_estimators=900,learning_rate=0.03,num_leaves=31,verbose=-1,n_jobs=4),X,yT,cv=kf)
rng=np.random.RandomState(0); sc=[]
for _ in range(3000):
    i=rng.randint(0,n,322)
    sc.append(100-50*((np.abs(yI[i]-oof[i]).sum()/yI[i].sum())+(np.abs(yT[i]-oofT[i]).sum()/yT[i].sum())))
sc=np.array(sc)
print('   OOF 估计 %.3f  322条抽样: 均值 %.3f SD %.3f  95%%区间 [%.3f, %.3f]'%(100-50*(wm(yI,oof)+wm(yT,oofT)),sc.mean(),sc.std(),np.percentile(sc,2.5),np.percentile(sc,97.5)))

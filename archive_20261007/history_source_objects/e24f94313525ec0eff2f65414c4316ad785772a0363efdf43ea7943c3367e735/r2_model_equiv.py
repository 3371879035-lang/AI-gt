# -*- coding: utf-8 -*-
"""如果坚持训练模型, 它到底会不会给出与常数不同的预测?"""
import numpy as np, pandas as pd, lightgbm as lgb, warnings
from sklearn.model_selection import KFold
warnings.filterwarnings('ignore')
R=r'D:\AI+钢铁\复赛数据'
d=pd.read_csv(R+r'\复赛_train\train_samples.csv').merge(pd.read_csv(R+r'\复赛_train\train_features.csv'),on='sample_id')
e=pd.read_csv(R+r'\复赛_test\test_samples.csv').merge(pd.read_csv(R+r'\复赛_test\test_features.csv'),on='sample_id')
C=[c for c in d.columns if c not in ('sample_id','spout_no','tap_iron','tap_time_len')]
X=d[C+['spout_no']].values; Xe=e[C+['spout_no']].values
def wm(y,c): return np.abs(y-c).sum()/np.abs(y).sum()
kf=KFold(5,shuffle=True,random_state=0)
for tgt in ['tap_iron','tap_time_len']:
    y=d[tgt].values; oof=np.zeros(len(y))
    for trn,va in kf.split(X):
        m=lgb.LGBMRegressor(objective='mae',n_estimators=300,learning_rate=0.03,num_leaves=15,min_child_samples=30,
                            subsample=0.8,colsample_bytree=0.6,verbose=-1,random_state=0).fit(X[trn],y[trn])
        oof[va]=m.predict(X[va])
    c=np.median(y)
    print('=== %s ==='%tgt)
    print('  常数(中位数) c=%.3f : 训练集 WMAPE=%.5f'%(c,wm(y,c)))
    print('  LightGBM 5折CV预测    : WMAPE=%.5f  -> 比常数%s'%(wm(y,oof),'更差' if wm(y,oof)>wm(y,c) else '更好'))
    print('  模型预测分布: 均值 %.2f  标准差 %.2f  范围 [%.2f, %.2f]  (标签范围 [%.2f, %.2f])'%(oof.mean(),oof.std(),oof.min(),oof.max(),y.min(),y.max()))
    print('  模型预测与常数的平均绝对差: %.2f'%np.abs(oof-c).mean())
    # 完整训练后对测试集的预测散布
    m=lgb.LGBMRegressor(objective='mae',n_estimators=300,learning_rate=0.03,num_leaves=15,min_child_samples=30,
                        subsample=0.8,colsample_bytree=0.6,verbose=-1,random_state=0).fit(X,y)
    pe=m.predict(Xe)
    print('  (全量训练后) 测试集预测: 均值 %.2f 标准差 %.2f 范围 [%.2f, %.2f]'%(pe.mean(),pe.std(),pe.min(),pe.max()))
    print()

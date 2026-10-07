# -*- coding: utf-8 -*-
"""V2 首版提交: LGBM(L2)+LGBM(MAE)+Ridge 集成, 写 result.csv"""
import numpy as np, pandas as pd, warnings, json
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
import lightgbm as lgb
TR=r'D:\AI+钢铁\复赛_train'; TE=r'D:\AI+钢铁\复赛_test'
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
tpl=pd.read_csv(TE+r'\result_template(1).csv')
e=tpl[['sample_id']].merge(pd.read_csv(TE+r'\test_samples(1).csv'),on='sample_id').merge(pd.read_csv(TE+r'\test_features(1).csv'),on='sample_id')
print('测试集一对一:',len(e),'| 与模板顺序一致:',list(e.sample_id)==list(tpl.sample_id))
C=[c for c in d.columns if c not in ('sample_id','tap_iron','tap_time_len')]
X=d[C].values.astype(float); Xe=e[C].values.astype(float)
yI=d.tap_iron.values; yT=d.tap_time_len.values
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
def M_a(): return lgb.LGBMRegressor(objective='mae',n_estimators=900,learning_rate=0.03,num_leaves=31,min_child_samples=20,subsample=0.8,colsample_bytree=0.8,reg_lambda=1.0,verbose=-1,random_state=0,n_jobs=4)
def M_l2(): return lgb.LGBMRegressor(objective='l2',n_estimators=900,learning_rate=0.03,num_leaves=31,min_child_samples=20,subsample=0.8,colsample_bytree=0.8,reg_lambda=1.0,verbose=-1,random_state=0,n_jobs=4)
def M_r(): return make_pipeline(StandardScaler(),RidgeCV(alphas=np.logspace(-3,3,15)))
kf=KFold(5,shuffle=True,random_state=7)
res={}
for nm,mk in [('mae',M_a),('l2',M_l2),('ridge',M_r)]:
    res[nm]=(cross_val_predict(mk(),X,yI,cv=kf),cross_val_predict(mk(),X,yT,cv=kf))
# 权重搜索(在 OOF 上)
best=None
for wa in np.arange(0,1.01,0.05):
    for wl in np.arange(0,1.01-wa+1e-9,0.05):
        wr=1-wa-wl
        pI=wa*res['mae'][0]+wl*res['l2'][0]+wr*res['ridge'][0]
        pT=wa*res['mae'][1]+wl*res['l2'][1]+wr*res['ridge'][1]
        sc=100-50*(wm(yI,pI)+wm(yT,pT))
        if best is None or sc>best[0]: best=(sc,wa,wl,wr)
print('OOF 最优权重: mae=%.2f l2=%.2f ridge=%.2f -> 估计分 %.3f'%(best[1],best[2],best[3],best[0]))
print('  (单模型: mae %.2f | l2 %.2f | ridge %.2f)'%(100-50*(wm(yI,res['mae'][0])+wm(yT,res['mae'][1])),
      100-50*(wm(yI,res['l2'][0])+wm(yT,res['l2'][1])),100-50*(wm(yI,res['ridge'][0])+wm(yT,res['ridge'][1]))))
wa,wl,wr=best[1],best[2],best[3]
pI=np.zeros(len(Xe)); pT=np.zeros(len(Xe))
for w,mk in [(wa,M_a),(wl,M_l2),(wr,M_r)]:
    if w<=0: continue
    pI+=w*mk().fit(X,yI).predict(Xe); pT+=w*mk().fit(X,yT).predict(Xe)
pI=np.maximum(pI,1.0); pT=np.maximum(pT,1.0)
out=pd.DataFrame({'sample_id':e.sample_id.values,'pred_tap_iron':np.round(pI,6),'pred_tap_time_len':np.round(pT,6)})
p=TE+r'\result.csv'; out.to_csv(p,index=False,encoding='utf-8')
print(); print('已写出',p,out.shape)
print(out.describe().T.round(3).to_string())
print('训练标签对照: iron %.1f+-%.1f [%.1f,%.1f] | time %.1f+-%.1f [%.1f,%.1f]'%(yI.mean(),yI.std(),yI.min(),yI.max(),yT.mean(),yT.std(),yT.min(),yT.max()))
print('sample_id 与模板一致:',list(out.sample_id)==list(tpl.sample_id),'| 空值:',out.isna().sum().sum(),'| 最小值:',out[['pred_tap_iron','pred_tap_time_len']].min().min())

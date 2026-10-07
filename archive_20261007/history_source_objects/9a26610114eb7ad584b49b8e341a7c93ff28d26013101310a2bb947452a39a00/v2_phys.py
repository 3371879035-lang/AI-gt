# -*- coding: utf-8 -*-
"""物理机理特征库 + 线性/树模型检验"""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold
import lightgbm as lgb
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import RidgeCV
TR=r'D:\AI+钢铁\复赛_train'
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
C=[c for c in d.columns if c not in ('sample_id','tap_iron','tap_time_len')]
X=d[C].values.astype(float); y=d.tap_iron.values.astype(float); yT=d.tap_time_len.values.astype(float)
i={c:k for k,c in enumerate(C)}
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
F={}
F['kinetic']=X[:,i['air_volume']]*X[:,i['air_speed']]**2
F['massflow']=X[:,i['air_volume']]*X[:,i['air_speed']]
F['permeability']=X[:,i['air_volume']]**2/np.maximum(X[:,i['total_press_diff']],1e-6)
F['oxy_ratio']=X[:,i['oxygen']]/np.maximum(X[:,i['air_volume']],1e-6)
F['coal_ratio']=X[:,i['coal_rate']]/np.maximum(X[:,i['air_volume']],1e-6)
F['fuel_coke']=X[:,i['fuel_rate']]/np.maximum(X[:,i['coke_rate']],1e-6)
F['heat']=X[:,i['hot_air_temp']]*X[:,i['air_volume']]
F['thrust']=X[:,i['air_volume']]*X[:,i['hot_air_press']]
F['t_diff']=X[:,i['furnace_top_temp_avg']]-X[:,i['furnace_throat_temp']]
F['press_ratio']=X[:,i['furnace_top_press']]/np.maximum(X[:,i['total_press_diff']],1e-6)
F['gas_coal']=X[:,i['gas_rate']]*X[:,i['coal_rate']]
F['pig_oxy']=X[:,i['pig']]*X[:,i['oxygen']]
F['pig_vol']=X[:,i['pig']]*X[:,i['air_volume']]
F['iron_grade']=X[:,i['all_quality']]*X[:,i['consumption']]
F['humidity_burden']=X[:,i['humidity']]*X[:,i['coal_rate']]
XL=np.hstack([X]+[F[k].reshape(-1,1) for k in F])
print('扩展后特征数:',XL.shape[1])
kf=KFold(5,shuffle=True,random_state=0)
def cv(Fm,model,nm):
    p=np.zeros(len(X)); pT=np.zeros(len(X))
    for tr,va in kf.split(Fm):
        m1=model(); m1.fit(Fm[tr],y[tr]); p[va]=m1.predict(Fm[va])
        m2=model(); m2.fit(Fm[tr],yT[tr]); pT[va]=m2.predict(Fm[va])
    print('   %-26s iron %.5f | time %.5f | 分 %.3f'%(nm,wm(y,p),wm(yT,pT),100-50*(wm(y,p)+wm(yT,pT))),flush=True)
def LT(): return lgb.LGBMRegressor(objective='l2',n_estimators=1500,learning_rate=0.03,num_leaves=15,max_depth=3,min_child_samples=20,subsample=0.8,colsample_bytree=0.8,linear_tree=True,verbose=-1,n_jobs=8)
def RD(): return make_pipeline(StandardScaler(),RidgeCV(alphas=np.logspace(-3,3,15)))
cv(X,LT,'原始21特征 + linear_tree')
cv(XL,LT,'原始+物理特征 + linear_tree')
cv(XL,RD,'原始+物理特征 + Ridge')
cv(X,RD,'原始21特征 + Ridge')

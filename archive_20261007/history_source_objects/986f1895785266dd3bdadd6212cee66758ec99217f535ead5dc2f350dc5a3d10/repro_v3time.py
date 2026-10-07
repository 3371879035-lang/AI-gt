# -*- coding: utf-8 -*-
"""复现 GPT V3 的 time-surface 模型, 并在训练集上做 5折OOF (本地可比指标)"""
import numpy as np, pandas as pd, warnings, time, os
warnings.filterwarnings('ignore')
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from catboost import CatBoostRegressor
W=r'D:\AI+钢铁\work'; TR=r'D:\AI+钢铁\复赛_train'
SEEDS=[42,137,271]
TCOLS=['total_press_diff','furnace_throat_temp','hot_air_temp','coal_rate','all_quality','air_press_ratio','spout_no']
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
X=d[TCOLS].to_numpy(float); yt=d.tap_time_len.to_numpy(float); n=len(d)
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
def v3_time_predict(Xtr,ytr,Xte):
    yy=np.log(ytr)
    st=SplineTransformer(n_knots=5,degree=3,include_bias=False); A=st.fit_transform(Xtr); V=st.transform(Xte)
    sc=StandardScaler(); A=sc.fit_transform(A); V=sc.transform(V)
    base=Ridge(alpha=1.0).fit(A,yy); bt=base.predict(A); bv=base.predict(V)
    ia,ib=TCOLS.index('coal_rate'),TCOLS.index('all_quality')
    sp=SplineTransformer(n_knots=6,degree=3,include_bias=False,knots='quantile')
    P=sp.fit_transform(Xtr[:,[ia,ib]]); Q=sp.transform(Xte[:,[ia,ib]])
    p=P.shape[1]//2; U,Wp=P[:,:p],P[:,p:]; R,S=Q[:,:p],Q[:,p:]
    Z=(U[:,:,None]*Wp[:,None,:]).reshape(len(P),-1); Zt=(R[:,:,None]*S[:,None,:]).reshape(len(Q),-1)
    sc2=StandardScaler(); Z=sc2.fit_transform(Z); Zt=sc2.transform(Zt)
    pair=Ridge(alpha=100.0).fit(Z,yy-bt); mt=bt+pair.predict(Z); mv=bv+pair.predict(Zt)
    direct=np.zeros(len(Xte)); residual=np.zeros(len(Xte))
    for seed in SEEDS:
        c=CatBoostRegressor(depth=4,iterations=1100,learning_rate=.035,l2_leaf_reg=6,loss_function='RMSE',verbose=False,allow_writing_files=False,thread_count=8,random_seed=seed)
        c.fit(Xtr,yy); direct+=np.exp(c.predict(Xte))/len(SEEDS)
        r=CatBoostRegressor(depth=2,iterations=1800,learning_rate=.025,l2_leaf_reg=20,loss_function='RMSE',verbose=False,allow_writing_files=False,thread_count=8,random_seed=seed)
        r.fit(Xtr,yy-mt); residual+=np.exp(mv+r.predict(Xte))/len(SEEDS)
    return 0.70*residual+0.30*direct
t0=time.time()
oof=np.zeros(n)
for k,(tr,va) in enumerate(KFold(5,shuffle=True,random_state=0).split(X)):
    oof[va]=v3_time_predict(X[tr],yt[tr],X[va])
    print('  fold%d done  %.0fs  fold WMAPE=%.5f'%(k,time.time()-t0,wm(yt[va],oof[va])),flush=True)
print()
print('【GPT V3 time-surface】OOF: WMAPE_time = %.5f  (常数基线 %.5f)'%(wm(yt,oof),wm(yt,np.median(yt))))
print('【我们之前最好】      OOF: WMAPE_time = 0.04004 (28模型L1堆叠)')
np.save(W+r'\v3time_oof.npy',oof)

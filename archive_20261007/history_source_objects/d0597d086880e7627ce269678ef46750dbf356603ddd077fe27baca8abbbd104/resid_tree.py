# -*- coding: utf-8 -*-
"""最后一框: 用树模型(可捕捉阈值/不光滑结构)拟合V10残差; 并估计噪声底"""
import sys, numpy as np, pandas as pd, warnings, time
warnings.filterwarnings('ignore')
sys.path.insert(0, r'D:\AI+钢铁\work\gpt_repo\work\parallel_rsi_v10_20260923\code')
from core import read_train, metrics, IC, TC, UC, ALL_FEATURES
sys.path.insert(0, r'D:\AI+钢铁\work')
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
W=r'D:\AI+钢铁\work'
D=read_train(W+r'\gpt_repo\work\round2_v2_20260922_96.2534\data')
y=D[['tap_iron','tap_time_len']].to_numpy(float); n=len(D)
cache=np.load(W+r'\anchor_cache.npz'); raw=np.load(W+r'\v11_raw3.npz')
def wm1(a,b): return np.abs(a-b).sum()/np.abs(a).sum()
print('=== 树模型拟合 V10 残差 (5折, seed0+seed99) ===')
for seed in (0,99):
    V7A=np.zeros((n,2))
    for k in range(5): V7A[cache['s%d_f%d_va'%(seed,k)]]=cache['s%d_f%d_V7A'%(seed,k)]
    tp=.25*V7A[:,1]+.75*raw['s%d_time_base'%seed]
    r35=np.exp(raw['s%d_i35_base'%seed]+.35*np.log(tp)); r50=np.exp(raw['s%d_i50_base'%seed]+.50*np.log(tp))
    iron=.5*V7A[:,0]+.5*np.sqrt(r35*r50)
    X=D[ALL_FEATURES].to_numpy(float)
    for tname,pred,tidx in [('time',tp,1),('iron',iron,0)]:
        res=y[:,tidx]-pred
        corr=np.zeros(n)
        for k in range(5):
            tr=cache['s%d_f%d_tr'%(seed,k)]; va=cache['s%d_f%d_va'%(seed,k)]
            m=lgb.LGBMRegressor(objective='l2',n_estimators=400,learning_rate=0.03,num_leaves=15,min_child_samples=30,verbose=-1,n_jobs=8)
            m.fit(X[tr],res[tr]); corr[va]=m.predict(X[va])
        base=wm1(res,np.zeros(n)); new=wm1(res,corr)
        print('  seed%-3d %-5s 残差可解释改善 %+.5f  (修正后WMAFE %.5f vs 原 %.5f)'%(seed,tname,base-new,new,base),flush=True)
print()
print('=== 噪声底估计 (V10残差 与 V8残差 的协方差) ===')
for seed in (0,):
    V7A=np.zeros((n,2))
    for k in range(5): V7A[cache['s%d_f%d_va'%(seed,k)]]=cache['s%d_f%d_V7A'%(seed,k)]
    tp=.25*V7A[:,1]+.75*raw['s%d_time_base'%seed]
    r35=np.exp(raw['s%d_i35_base'%seed]+.35*np.log(tp)); r50=np.exp(raw['s%d_i50_base'%seed]+.50*np.log(tp))
    v10i=.5*V7A[:,0]+.5*np.sqrt(r35*r50)
    v10t=tp
    v8=np.load(W+r'\v8_oof.npz')['oV8'] if False else None
for nm,pred,t in [('V10-time',v10t,1),('V10-iron',v10i,0)]:
    r=y[:,t]-pred
    print('  %-9s 残差 std = %.3f  (MAE %.3f)'%(nm,r.std(),np.abs(r).mean()))
print()
print('对照: 榜首96.4633 -> WMAPE之和 0.0707; 我们V10本地 %.5f'%(wm1(y[:,0],v10i)+wm1(y[:,1],v10t)))

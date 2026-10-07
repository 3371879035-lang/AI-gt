# -*- coding: utf-8 -*-
"""验证并改进 latent-joint: iron = exp(f(log(iron)-c*log(time)) + c*log(time_pred))"""
import numpy as np, pandas as pd, warnings, time
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold
from catboost import CatBoostRegressor
W=r'D:\AI+钢铁\work'; TR=r'D:\AI+钢铁\复赛_train'
IF=['air_volume','oxygen','pig','total_press_diff','consumption','fuel_rate','furnace_throat_temp','hot_air_temp','all_quality','lower_press_diff','coal_rate','air_press_ratio']
TF=['total_press_diff','furnace_throat_temp','hot_air_temp','coal_rate','all_quality','air_press_ratio','spout_no']
UC=list(dict.fromkeys(IF+TF))
SEEDS=[42,137,271]
PD=dict(depth=4,iterations=1100,learning_rate=.035,l2_leaf_reg=6,loss_function='RMSE')
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
yI=d.tap_iron.to_numpy(float); yT=d.tap_time_len.to_numpy(float); n=len(d)
z=np.load(W+r'\family_oof.npz'); fI=z['fI']; fT=z['fT']
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
print('基准: family iron %.5f | family time %.5f'%(wm(yI,fI),wm(yT,fT)))
print()
# latent-joint OOF
t0=time.time()
lat={}
for c in [0.25,0.35,0.45]:
    pz=np.zeros(n)
    for tr,va in KFold(5,shuffle=True,random_state=0).split(d):
        X=d.iloc[tr][UC].to_numpy(float); Xt=d.iloc[va][UC].to_numpy(float)
        tgt=np.log(yI[tr])-c*np.log(yT[tr])
        pr=np.zeros(len(va))
        for s in SEEDS:
            m=CatBoostRegressor(verbose=False,allow_writing_files=False,thread_count=8,random_seed=s,**PD); m.fit(X,tgt)
            pr+=m.predict(Xt)/len(SEEDS)
        pz[va]=pr
    iron_lat=np.exp(pz+c*np.log(fT))   # 用 family 的时长OOF反解
    lat[c]=iron_lat
    print('  c=%.2f  latent-joint iron WMAPE %.5f  (独立)  [%.0fs]'%(c,wm(yI,iron_lat),time.time()-t0),flush=True)
print()
print('=== 与 family iron / stack iron 融合 ===')
za=np.load(W+r'\v2_routeA_src.npz',allow_pickle=True); zn=np.load(W+r'\dreamrsi_new.npz',allow_pickle=True)
print('  组合(不同权重):')
for c in [0.25,0.35,0.45]:
    best=None
    for w in np.arange(0,1.001,0.05):
        for w2 in np.arange(0,1.001-w+1e-9,0.05):
            w3=1-w-w2
            if w3<-1e-9: continue
            p=w*lat[c]+w2*fI  # 只和family混, 先看
            v=wm(yI,p)
            if best is None or v<best[0]: best=(v,w,w2)
    print('    c=%.2f: family+latent 最优 w_latent=%.2f w_family=%.2f -> %.5f'%(c,best[1],best[2],best[0]))

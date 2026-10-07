# -*- coding: utf-8 -*-
"""最后冲刺: 多样条曲面搜索(time/iron) + 三方OOF最优融合"""
import numpy as np, pandas as pd, warnings, time, itertools
warnings.filterwarnings('ignore')
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from catboost import CatBoostRegressor
W=r'D:\AI+钢铁\work'; TR=r'D:\AI+钢铁\复赛_train'
SEEDS=[42,137,271]
IF=['air_volume','oxygen','pig','total_press_diff','consumption','fuel_rate','furnace_throat_temp','hot_air_temp','all_quality','lower_press_diff','coal_rate','air_press_ratio']
TF=['total_press_diff','furnace_throat_temp','hot_air_temp','coal_rate','all_quality','air_press_ratio','spout_no']
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
yI=d.tap_iron.to_numpy(float); yT=d.tap_time_len.to_numpy(float); n=len(d)
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
def fam(Xtr,ytr,Xte,cols,surfs=(),res_w=0.7,seeds=SEEDS,dep_res=3,it_res=1400,lr_res=.03,l2_res=12):
    X=Xtr[cols].to_numpy(float); Xt=Xte[cols].to_numpy(float); yy=np.log(ytr)
    st=SplineTransformer(n_knots=5,degree=3,include_bias=False); A=st.fit_transform(X); V=st.transform(Xt)
    sc=StandardScaler(); A=sc.fit_transform(A); V=sc.transform(V)
    main=Ridge(alpha=1.0).fit(A,yy); bt=main.predict(A); bv=main.predict(V)
    for surf in surfs:
        ia,ib=[cols.index(c) for c in surf]
        sp=SplineTransformer(n_knots=6,degree=3,include_bias=False,knots='quantile')
        P=sp.fit_transform(X[:,[ia,ib]]); Q=sp.transform(Xt[:,[ia,ib]])
        p=P.shape[1]//2; U,Wp=P[:,:p],P[:,p:]; R,S=Q[:,:p],Q[:,p:]
        Z=(U[:,:,None]*Wp[:,None,:]).reshape(len(P),-1); Zt=(R[:,:,None]*S[:,None,:]).reshape(len(Q),-1)
        sc2=StandardScaler(); Z=sc2.fit_transform(Z); Zt=sc2.transform(Zt)
        pr=Ridge(alpha=100.0).fit(Z,yy-bt); bt=bt+pr.predict(Z); bv=bv+pr.predict(Zt)
    direct=np.zeros(len(Xt)); residual=np.zeros(len(Xt))
    for s in seeds:
        c=CatBoostRegressor(depth=4,iterations=1100,learning_rate=.035,l2_leaf_reg=6,loss_function='RMSE',verbose=False,allow_writing_files=False,thread_count=8,random_seed=s)
        c.fit(X,yy); direct+=np.exp(c.predict(Xt))/len(seeds)
        r=CatBoostRegressor(depth=dep_res,iterations=it_res,learning_rate=lr_res,l2_leaf_reg=l2_res,loss_function='RMSE',verbose=False,allow_writing_files=False,thread_count=8,random_seed=s)
        r.fit(X,yy-bt); residual+=np.exp(bv+r.predict(Xt))/len(seeds)
    return direct,residual,res_w
def oof_t(yv,cols,surfs=(),res_w=0.7):
    o=np.zeros(n)
    for tr,va in KFold(5,shuffle=True,random_state=0).split(d):
        di,ri,_=fam(d.iloc[tr],yv[tr],d.iloc[va],cols,surfs,res_w)
        o[va]=res_w*ri+(1-res_w)*di
    return o
t0=time.time()
print('=== time 曲面搜索 (基准: coal_rate x all_quality = 0.03705) ===')
cands={
 'base1':[('coal_rate','all_quality')],
 'base2':[('coal_rate','all_quality'),('air_press_ratio','coal_rate')],
 'base3':[('coal_rate','all_quality'),('total_press_diff','hot_air_temp')],
 'base4':[('coal_rate','all_quality'),('furnace_throat_temp','hot_air_temp')],
}
tres={}
for k,s in cands.items():
    o=oof_t(yT,TF,surfs=s); tres[k]=o
    print('  %-8s -> time %.5f  (%.0fs)'%(k,wm(yT,o),time.time()-t0),flush=True)
np.savez(W+r'\time_surf_oof.npz',**tres)
print()
print('=== iron 曲面搜索 (基准: 无曲面 0.03764) ===')
ires={}
for k,s in {'none':(), 'cqa':(('coal_rate','all_quality'),), 'oxy_pig':(('oxygen','pig'),), 'oxy_cqa':(('oxygen','pig'),('coal_rate','all_quality'))}.items():
    o=oof_t(yI,IF,surfs=s,res_w=0.9); ires[k]=o
    print('  %-8s -> iron %.5f  (%.0fs)'%(k,wm(yI,o),time.time()-t0),flush=True)
np.savez(W+r'\iron_surf_oof.npz',**ires)
print('DONE',flush=True)

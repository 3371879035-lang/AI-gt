# -*- coding: utf-8 -*-
"""复现 GPT V2 的 family 结构, 铁量+时长都做 5折OOF; 并测试改进变体"""
import numpy as np, pandas as pd, warnings, time, itertools, json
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
def family(Xtr,ytr,Xte,cols,surf=None,knots=5,alpha=1.0,cres=(3,1400,0.03,12),cdir=(4,1100,0.035,6)):
    X=Xtr[cols].to_numpy(float); Xt=Xte[cols].to_numpy(float); yy=np.log(ytr)
    st=SplineTransformer(n_knots=knots,degree=3,include_bias=False); A=st.fit_transform(X); V=st.transform(Xt)
    sc=StandardScaler(); A=sc.fit_transform(A); V=sc.transform(V)
    main=Ridge(alpha=alpha).fit(A,yy); bt=main.predict(A); bv=main.predict(V)
    if surf is not None:
        ia,ib=[cols.index(c) for c in surf]
        sp=SplineTransformer(n_knots=6,degree=3,include_bias=False,knots='quantile')
        P=sp.fit_transform(X[:,[ia,ib]]); Q=sp.transform(Xt[:,[ia,ib]])
        p=P.shape[1]//2; U,Wp=P[:,:p],P[:,p:]; R,S=Q[:,:p],Q[:,p:]
        Z=(U[:,:,None]*Wp[:,None,:]).reshape(len(P),-1); Zt=(R[:,:,None]*S[:,None,:]).reshape(len(Q),-1)
        sc2=StandardScaler(); Z=sc2.fit_transform(Z); Zt=sc2.transform(Zt)
        pair=Ridge(alpha=100.0).fit(Z,yy-bt); bt=bt+pair.predict(Z); bv=bv+pair.predict(Zt)
    direct=np.zeros(len(Xt)); residual=np.zeros(len(Xt))
    for s in SEEDS:
        c=CatBoostRegressor(depth=cdir[0],iterations=cdir[1],learning_rate=cdir[2],l2_leaf_reg=cdir[3],loss_function='RMSE',verbose=False,allow_writing_files=False,thread_count=8,random_seed=s)
        c.fit(X,yy); direct+=np.exp(c.predict(Xt))/len(SEEDS)
        r=CatBoostRegressor(depth=cres[0],iterations=cres[1],learning_rate=cres[2],l2_leaf_reg=cres[3],loss_function='RMSE',verbose=False,allow_writing_files=False,thread_count=8,random_seed=s)
        r.fit(X,yy-bt); residual+=np.exp(bv+r.predict(Xt))/len(SEEDS)
    return direct,residual
def oof(cols,surf=None,tag='',**kw):
    t0=time.time(); oI=np.zeros(n); oT=np.zeros(n)
    D=d  # DataFrame with columns
    for tr,va in KFold(5,shuffle=True,random_state=0).split(d):
        dtr=d.iloc[tr]; dva=d.iloc[va]
        di,ri=family(dtr,yI[tr],dva,cols,surf,**kw)
        oI[va]=0.70*(0.90*ri+0.10*di)
        dt,rt=family(dtr,yT[tr],dva,cols,surf,**kw)
        oT[va]=0.70*rt+0.30*dt
    wi,wt=wm(yI,oI),wm(yT,oT)
    print('  %-38s iron %.5f  time %.5f  score %.3f  (%.0fs)'%(tag,wi,wt,100-50*(wi+wt),time.time()-t0),flush=True)
    return oI,oT
print('=== 复现 GPT 结构 (铁量用IF特征, 时长用TF特征) ===')
oI,oT=oof(IF,None,'GPT-V2 iron-family (IF)')
_,_=oof(TF,None,'GPT-V2 time-family (TF)')
_,_=oof(TF,('coal_rate','all_quality'),'GPT-V3 time (+coal_rate x all_quality 曲面)')
print()
print('对照: 我们 28模型堆叠 OOF iron 0.03850 / time 0.04004 -> 96.073')
np.savez(W+r'\repro_family_oof.npz',oI=oI,oT=oT)

# -*- coding: utf-8 -*-
"""family式 latent 调参"""
import numpy as np, pandas as pd, warnings, time
warnings.filterwarnings('ignore')
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from catboost import CatBoostRegressor
W=r'D:\AI+钢铁\work'; TR=r'D:\AI+钢铁\复赛_train'
IF=['air_volume','oxygen','pig','total_press_diff','consumption','fuel_rate','furnace_throat_temp','hot_air_temp','all_quality','lower_press_diff','coal_rate','air_press_ratio']
TF=['total_press_diff','furnace_throat_temp','hot_air_temp','coal_rate','all_quality','air_press_ratio','spout_no']
UC=list(dict.fromkeys(IF+TF)); CQA=('coal_rate','all_quality')
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
yI=d.tap_iron.to_numpy(float); yT=d.tap_time_len.to_numpy(float); n=len(d)
z=np.load(W+r'\family_oof.npz'); fT=z['fT']
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
SEEDS=[42,137,271]
def famlat(Xtr,yi,yt,Xte,tt,c,res_w=0.7,surfs=(CQA,),dep_res=2,it_res=1800,lr_res=.025,l2_res=20,seeds=SEEDS):
    cols=UC; X=Xtr[cols].to_numpy(float); Xt=Xte[cols].to_numpy(float)
    yy=np.log(yi)-c*np.log(yt)
    st=SplineTransformer(n_knots=5,degree=3,include_bias=False); A=st.fit_transform(X); V=st.transform(Xt)
    sc=StandardScaler(); A=sc.fit_transform(A); V=sc.transform(V)
    main=Ridge(alpha=1.0).fit(A,yy); bt=main.predict(A); bv=main.predict(V)
    for surf in surfs:
        ia,ib=[cols.index(x) for x in surf]
        sp=SplineTransformer(n_knots=6,degree=3,include_bias=False,knots='quantile')
        P=sp.fit_transform(X[:,[ia,ib]]); Q=sp.transform(Xt[:,[ia,ib]])
        p=P.shape[1]//2; U,Wp=P[:,:p],P[:,p:]; R,S=Q[:,:p],Q[:,p:]
        Z=(U[:,:,None]*Wp[:,None,:]).reshape(len(P),-1); Zt=(R[:,:,None]*S[:,None,:]).reshape(len(Q),-1)
        sc2=StandardScaler(); Z=sc2.fit_transform(Z); Zt=sc2.transform(Zt)
        pr=Ridge(alpha=100.0).fit(Z,yy-bt); bt=bt+pr.predict(Z); bv=bv+pr.predict(Zt)
    res=np.zeros(len(Xt)); dir_=np.zeros(len(Xt))
    for s in seeds:
        c_=CatBoostRegressor(depth=4,iterations=1100,learning_rate=.035,l2_leaf_reg=6,loss_function='RMSE',verbose=False,allow_writing_files=False,thread_count=8,random_seed=s)
        c_.fit(X,yy); dir_+=c_.predict(Xt)/len(seeds)
        r=CatBoostRegressor(depth=dep_res,iterations=it_res,learning_rate=lr_res,l2_leaf_reg=l2_res,loss_function='RMSE',verbose=False,allow_writing_files=False,thread_count=8,random_seed=s)
        r.fit(X,yy-bt); res+=(bv+r.predict(Xt))/len(seeds)
    return np.exp(res_w*res+(1-res_w)*dir_+c*np.log(tt))
def run(tag,**kw):
    t0=time.time(); o=np.zeros(n)
    for tr,va in KFold(5,shuffle=True,random_state=0).split(d):
        o[va]=famlat(d.iloc[tr],yI[tr],yT[tr],d.iloc[va],fT[va],**kw)
    v=wm(yI,o)
    print('  %-42s iron %.5f (%.0fs)'%(tag,v,time.time()-t0),flush=True)
    return v,o
res={}
for tag,kw in [('c0.35 res0.7 曲面CQA',dict(c=0.35)),
               ('c0.35 res0.9 曲面CQA',dict(c=0.35,res_w=0.9)),
               ('c0.25 res0.7 曲面CQA',dict(c=0.25)),
               ('c0.45 res0.7 曲面CQA',dict(c=0.45)),
               ('c0.35 res0.7 无曲面 ',dict(c=0.35,surfs=())),
               ('c0.35 res0.7 双曲面',dict(c=0.35,surfs=(CQA,('oxygen','pig')))),
               ('c0.35 res0.5 曲面CQA',dict(c=0.35,res_w=0.5))]:
    v,o=run(tag,**kw); res[tag]=(v,o)
np.savez(W+r'\famlat_tune.npz',**{k:v[1] for k,v in res.items()})
best=min(res.items(),key=lambda kv:kv[1][0])
print(); print('最优: %s -> %.5f'%(best[0],best[1][0]))
print('DONE',flush=True)

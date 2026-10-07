# -*- coding: utf-8 -*-
"""latent 变体搜索: 多c平均 / family式latent / 更多种子"""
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
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
z=np.load(W+r'\family_oof.npz'); fT=z['fT']
z2=np.load(W+r'\iron_surf_oof.npz'); fam_cqa=z2['cqa']
SEEDS=[42,137,271]
def latent_plain(Xtr,yi,yt,Xte,tt,c,seeds=SEEDS):
    X=Xtr[UC].to_numpy(float); Xt=Xte[UC].to_numpy(float)
    tgt=np.log(yi)-c*np.log(yt); pz=np.zeros(len(Xt))
    for s in seeds:
        m=CatBoostRegressor(depth=4,iterations=1100,learning_rate=.035,l2_leaf_reg=6,loss_function='RMSE',verbose=False,allow_writing_files=False,thread_count=8,random_seed=s)
        m.fit(X,tgt); pz+=m.predict(Xt)/len(seeds)
    return np.exp(pz+c*np.log(tt))
def latent_family(Xtr,yi,yt,Xte,tt,colsof,c,surfs=(),seeds=SEEDS):
    """用 family 结构(样条主函数+曲面+CatBoost残差)拟合 latent"""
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
        r=CatBoostRegressor(depth=2,iterations=1800,learning_rate=.025,l2_leaf_reg=20,loss_function='RMSE',verbose=False,allow_writing_files=False,thread_count=8,random_seed=s)
        r.fit(X,yy-bt); res+=(bv+r.predict(Xt))/len(seeds)
    pz=0.7*res+0.3*dir_
    return np.exp(pz+c*np.log(tt))
t0=time.time()
CS=[0.25,0.35,0.45]
oofs={}
for c in CS:
    o=np.zeros(n)
    for tr,va in KFold(5,shuffle=True,random_state=0).split(d):
        o[va]=latent_plain(d.iloc[tr],yI[tr],yT[tr],d.iloc[va],fT[va],c)
    oofs['plain%.2f'%c]=o
    print('  plain c=%.2f -> %.5f  (%.0fs)'%(c,wm(yI,o),time.time()-t0),flush=True)
mgm=np.mean([oofs['plain%.2f'%c] for c in CS],axis=0)
oofs['mgm']=mgm
print('  多c平均(MGM式) -> %.5f'%wm(yI,mgm),flush=True)
# family式 latent
o=np.zeros(n)
for tr,va in KFold(5,shuffle=True,random_state=0).split(d):
    o[va]=latent_family(d.iloc[tr],yI[tr],yT[tr],d.iloc[va],fT[va],UC,0.35,surfs=(CQA,))
oofs['famlat']=o
print('  family式 latent(c=0.35,带曲面) -> %.5f  (%.0fs)'%(wm(yI,o),time.time()-t0),flush=True)
np.savez(W+r'\latent_variants.npz',**oofs)
# 组合: family_cqa + 各latent + stack
za=np.load(W+r'\v2_routeA_src.npz',allow_pickle=True); zn=np.load(W+r'\dreamrsi_new.npz',allow_pickle=True)
from scipy.optimize import linprog
PI=np.vstack([za['PI'],zn['PI']])
def fit_l1(P,y):
    k,m=P.shape; cc=np.r_[np.zeros(k+1),np.ones(m)]; Pn=P.T
    A=np.vstack([np.hstack([-Pn,-np.ones((m,1)),-np.eye(m)]),np.hstack([Pn,np.ones((m,1)),-np.eye(m)])])
    r=linprog(cc,A_ub=A,b_ub=np.r_[-y,y],bounds=[(0,None)]*k+[(None,None)]+[(0,None)]*m,method='highs'); return r.x[:k],r.x[k]
sI=np.zeros(n)
for tr,va in KFold(5,shuffle=True,random_state=1).split(d):
    w,b=fit_l1(PI[:,tr],yI[tr]); sI[va]=PI[:,va].T@w+b
print(); print('=== 铁量最优组合(OOF) ===')
for k,o in oofs.items():
    best=None
    for a in np.arange(0,1.001,0.05):
        for b in np.arange(0,1.001-a+1e-9,0.05):
            cc=1-a-b
            if cc<-1e-9: continue
            p=a*fam_cqa+b*o+cc*sI; v=wm(yI,p)
            if best is None or v<best[0]: best=(v,a,b,cc)
    print('  family_cqa + %-9s + stack(%.2f): 最优 %.2f/%.2f/%.2f -> %.5f'%(k,best[3],best[1],best[2],best[3],best[0]))
print('DONE',flush=True)

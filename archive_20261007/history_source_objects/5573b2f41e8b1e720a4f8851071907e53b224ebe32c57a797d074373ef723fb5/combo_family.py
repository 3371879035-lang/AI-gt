# -*- coding: utf-8 -*-
"""组合: 我们的铁量(stack) + GPT的时长(样条曲面family) ; 并做OOF最优融合"""
import numpy as np, pandas as pd, warnings, time, os
warnings.filterwarnings('ignore')
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from scipy.optimize import linprog,nnls
from catboost import CatBoostRegressor
W=r'D:\AI+钢铁\work'; TR=r'D:\AI+钢铁\复赛_train'; TE=r'D:\AI+钢铁\复赛_test'
SEEDS=[42,137,271]
IF=['air_volume','oxygen','pig','total_press_diff','consumption','fuel_rate','furnace_throat_temp','hot_air_temp','all_quality','lower_press_diff','coal_rate','air_press_ratio']
TF=['total_press_diff','furnace_throat_temp','hot_air_temp','coal_rate','all_quality','air_press_ratio','spout_no']
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
tpl=pd.read_csv(TE+r'\result_template(1).csv')
e=tpl[['sample_id']].merge(pd.read_csv(TE+r'\test_samples(1).csv'),on='sample_id').merge(pd.read_csv(TE+r'\test_features(1).csv'),on='sample_id')
yI=d.tap_iron.to_numpy(float); yT=d.tap_time_len.to_numpy(float); n=len(d)
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
def family(Xtr,ytr,Xte,cols,surf=None,res_w=0.70,seeds=SEEDS):
    X=Xtr[cols].to_numpy(float); Xt=Xte[cols].to_numpy(float); yy=np.log(ytr)
    st=SplineTransformer(n_knots=5,degree=3,include_bias=False); A=st.fit_transform(X); V=st.transform(Xt)
    sc=StandardScaler(); A=sc.fit_transform(A); V=sc.transform(V)
    main=Ridge(alpha=1.0).fit(A,yy); bt=main.predict(A); bv=main.predict(V)
    if surf is not None:
        ia,ib=[cols.index(c) for c in surf]
        sp=SplineTransformer(n_knots=6,degree=3,include_bias=False,knots='quantile')
        P=sp.fit_transform(X[:,[ia,ib]]); Q=sp.transform(Xt[:,[ia,ib]])
        p=P.shape[1]//2; U,Wp=P[:,:p],P[:,p:]; R,S=Q[:,:p],Q[:,p:]
        Z=(U[:,:,None]*Wp[:,None,:]).reshape(len(P),-1); Zt=(R[:,:,None]*S[:,None,:]).reshape(len(Q),-1)
        sc2=StandardScaler(); Z=sc2.fit_transform(Z); Zt=sc2.transform(Zt)
        pair=Ridge(alpha=100.0).fit(Z,yy-bt); bt=bt+pair.predict(Z); bv=bv+pair.predict(Zt)
    direct=np.zeros(len(Xt)); residual=np.zeros(len(Xt))
    for s in seeds:
        c=CatBoostRegressor(depth=4,iterations=1100,learning_rate=.035,l2_leaf_reg=6,loss_function='RMSE',verbose=False,allow_writing_files=False,thread_count=8,random_seed=s)
        c.fit(X,yy); direct+=np.exp(c.predict(Xt))/len(seeds)
        r=CatBoostRegressor(depth=2 if surf is not None else 3,iterations=1800 if surf is not None else 1400,
                            learning_rate=.025 if surf is not None else .03,l2_leaf_reg=20 if surf is not None else 12,
                            loss_function='RMSE',verbose=False,allow_writing_files=False,thread_count=8,random_seed=s)
        r.fit(X,yy-bt); residual+=np.exp(bv+r.predict(Xt))/len(seeds)
    return direct,residual
t0=time.time()
# ---- 1) family OOF (铁量=0.9res+0.1dir ; 时长=0.7res+0.3dir 带曲面) ----
fI=np.zeros(n); fT=np.zeros(n)
for tr,va in KFold(5,shuffle=True,random_state=0).split(d):
    dtr, dva = d.iloc[tr], d.iloc[va]
    di,ri=family(dtr,yI[tr],dva,IF); fI[va]=0.90*ri+0.10*di
    dt,rt=family(dtr,yT[tr],dva,TF,surf=('coal_rate','all_quality')); fT[va]=0.70*rt+0.30*dt
    print('  fold done %.0fs  iron %.5f time %.5f'%(time.time()-t0,wm(yI,fI),wm(yT,fT)),flush=True)
print('family OOF: iron %.5f  time %.5f'%(wm(yI,fI),wm(yT,fT)))
np.savez(W+r'\family_oof.npz',fI=fI,fT=fT)
# ---- 2) 我们的 stack OOF ----
za=np.load(W+r'\v2_routeA_src.npz',allow_pickle=True); zn=np.load(W+r'\dreamrsi_new.npz',allow_pickle=True)
PI=np.vstack([za['PI'],zn['PI']]); PT=np.vstack([za['PT'],zn['PT']])
def fit_l1(P,y):
    k,m=P.shape; c=np.r_[np.zeros(k+1),np.ones(m)]; Pn=P.T
    A=np.vstack([np.hstack([-Pn,-np.ones((m,1)),-np.eye(m)]),np.hstack([Pn,np.ones((m,1)),-np.eye(m)])])
    r=linprog(c,A_ub=A,b_ub=np.r_[-y,y],bounds=[(0,None)]*k+[(None,None)]+[(0,None)]*m,method='highs'); return r.x[:k],r.x[k]
def cv_stack(P,y):
    out=np.zeros(n)
    for tr,va in KFold(5,shuffle=True,random_state=1).split(y):
        w,b=fit_l1(P[:,tr],y[tr]); out[va]=P[:,va].T@w+b
    return out
sI=cv_stack(PI,yI); sT=cv_stack(PT,yT)
print('我们的stack OOF: iron %.5f  time %.5f'%(wm(yI,sI),wm(yT,sT)))
# ---- 3) 融合权重 ----
def best_blend(a,b,y):
    best=None
    for w in np.arange(0,1.001,0.05):
        v=wm(y,w*a+(1-w)*b)
        if best is None or v<best[0]: best=(v,w)
    return best[1],best[0]
wI,vI=best_blend(fI,sI,yI); wT,vT=best_blend(fT,sT,yT)
print('融合: iron family权重 %.2f -> %.5f | time family权重 %.2f -> %.5f'%(wI,vI,wT,vT))
print('==> 组合 OOF 估计分 %.3f'%(100-50*(vI+vT)))
np.savez(W+r'\blend_info.npz',wI=wI,wT=wT,vI=vI,vT=vT)
print('DONE',flush=True)

# -*- coding: utf-8 -*-
"""V9 最终: famlat(0.03695) + our_stack 融合 | V3 time | 全量重训 -> 提交"""
import numpy as np, pandas as pd, warnings, time, os, zipfile, hashlib
warnings.filterwarnings('ignore')
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from scipy.optimize import linprog
from catboost import CatBoostRegressor
W=r'D:\AI+钢铁\work'; TR=r'D:\AI+钢铁\复赛_train'; TE=r'D:\AI+钢铁\复赛_test'
SEEDS=[42,137,271]
IF=['air_volume','oxygen','pig','total_press_diff','consumption','fuel_rate','furnace_throat_temp','hot_air_temp','all_quality','lower_press_diff','coal_rate','air_press_ratio']
TF=['total_press_diff','furnace_throat_temp','hot_air_temp','coal_rate','all_quality','air_press_ratio','spout_no']
UC=list(dict.fromkeys(IF+TF)); CQA=('coal_rate','all_quality')
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
tpl=pd.read_csv(TE+r'\result_template(1).csv')
e=tpl[['sample_id']].merge(pd.read_csv(TE+r'\test_samples(1).csv'),on='sample_id').merge(pd.read_csv(TE+r'\test_features(1).csv'),on='sample_id')
yI=d.tap_iron.to_numpy(float); yT=d.tap_time_len.to_numpy(float); n=len(d)
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
def fam_struct(Xtr,ytr,Xte,cols,surfs=(),res_w=0.7,dep_res=2,it_res=1800,lr_res=.025,l2_res=20,seeds=SEEDS,logspace=True):
    X=Xtr[cols].to_numpy(float); Xt=Xte[cols].to_numpy(float); yy=np.log(ytr) if logspace else ytr.copy()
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
    pz=res_w*res+(1-res_w)*dir_
    return np.exp(pz) if logspace else pz
t0=time.time()
# OOF (复用已算好的)
zf=np.load(W+r'\family_oof.npz'); v3_time_oof=zf['fT']
z2=np.load(W+r'\famlat_tune.npz'); famlat_oof=z2['c0.35 res0.7 无曲面 ']
za=np.load(W+r'\v2_routeA_src.npz',allow_pickle=True); zn=np.load(W+r'\dreamrsi_new.npz',allow_pickle=True)
PI=np.vstack([za['PI'],zn['PI']]); PT=np.vstack([za['PT'],zn['PT']])
def fit_l1(P,y):
    k,m=P.shape; cc=np.r_[np.zeros(k+1),np.ones(m)]; Pn=P.T
    A=np.vstack([np.hstack([-Pn,-np.ones((m,1)),-np.eye(m)]),np.hstack([Pn,np.ones((m,1)),-np.eye(m)])])
    r=linprog(cc,A_ub=A,b_ub=np.r_[-y,y],bounds=[(0,None)]*k+[(None,None)]+[(0,None)]*m,method='highs'); return r.x[:k],r.x[k]
sI=np.zeros(n); sT=np.zeros(n)
for tr,va in KFold(5,shuffle=True,random_state=1).split(d):
    w,b=fit_l1(PI[:,tr],yI[tr]); sI[va]=PI[:,va].T@w+b
    w,b=fit_l1(PT[:,tr],yT[tr]); sT[va]=PT[:,va].T@w+b
print('OOF: famlat %.5f | our_stack iron %.5f / time %.5f | V3 time %.5f'%(wm(yI,famlat_oof),wm(yI,sI),wm(yT,sT),wm(yT,v3_time_oof)))
best=None
for a in np.arange(0,1.001,0.05):
    v=wm(yI,a*famlat_oof+(1-a)*sI)
    if best is None or v<best[0]: best=(v,a)
wI=best[1]; print('iron 融合: famlat %.2f + our_stack %.2f -> %.5f'%(wI,1-wI,best[0]))
best=None
for a in np.arange(0,1.001,0.05):
    v=wm(yT,a*v3_time_oof+(1-a)*sT)
    if best is None or v<best[0]: best=(v,a)
wT=best[1]; print('time 融合: V3 %.2f + our_stack %.2f -> %.5f'%(wT,1-wT,best[0]))
print('==> OOF 最终估计分 %.3f'%(100-50*(best[0]+ (wm(yI,wI*famlat_oof+(1-wI)*sI)))),flush=True)
# ---- 全量重训 ----
time_v3=fam_struct(d,yT,e,TF,surfs=(CQA,),res_w=0.70,dep_res=2,it_res=1800,lr_res=.025,l2_res=20)
lat_struct=fam_struct(d,np.exp(np.log(yI)-0.35*np.log(yT)),e,UC,surfs=(),res_w=0.70,dep_res=2,it_res=1800,lr_res=.025,l2_res=20,logspace=True)
iron_famat=lat_struct*np.exp(0.35*np.log(time_v3))
our=pd.read_csv(TE+r'\result.csv')
pI=wI*iron_famat+(1-wI)*our.pred_tap_iron.to_numpy(float)
pT=wT*time_v3+(1-wT)*our.pred_tap_time_len.to_numpy(float)
pI=np.maximum(pI,1.0); pT=np.maximum(pT,1.0)
out=pd.DataFrame({'sample_id':tpl.sample_id.values,'pred_tap_iron':np.round(pI,8),'pred_tap_time_len':np.round(pT,8)})
csv=TE+r'\result_v9.csv'; out.to_csv(csv,index=False,encoding='utf-8')
zp=r'D:\AI+钢铁\submit_v9_spline_latent.zip'
if os.path.exists(zp): os.remove(zp)
zz=zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED); zz.write(csv,'result.csv'); zz.close()
print(); print('已写 %s | %s (%d bytes)'%(csv,zp,os.path.getsize(zp)))
print('编号一致:',list(out.sample_id)==list(tpl.sample_id),'| 全正有限:',bool(np.isfinite(out[['pred_tap_iron','pred_tap_time_len']].values).all() and (out[['pred_tap_iron','pred_tap_time_len']]>0).all().all()))
print('sha256:',hashlib.sha256(open(zp,'rb').read()).hexdigest())
print(out.describe().T.round(2).to_string())
print('DONE',flush=True)


# -*- coding: utf-8 -*-
"""最终流水线: family(带曲面) + latent-joint + 我们的stack -> OOF定权重 -> 全量重训 -> 提交"""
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
UC=list(dict.fromkeys(IF+TF))
CQA=('coal_rate','all_quality')
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
tpl=pd.read_csv(TE+r'\result_template(1).csv')
e=tpl[['sample_id']].merge(pd.read_csv(TE+r'\test_samples(1).csv'),on='sample_id').merge(pd.read_csv(TE+r'\test_features(1).csv'),on='sample_id')
yI=d.tap_iron.to_numpy(float); yT=d.tap_time_len.to_numpy(float); n=len(d)
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
def family(Xtr,ytr,Xte,cols,surfs=(),res_w=0.7,dep_res=3,it_res=1400,lr_res=.03,l2_res=12,cat_feats=None,seeds=SEEDS):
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
    return direct,residual
def latent_pred(Xtr,ytr_iron,ytr_time,Xte,time_te,c=0.35,seeds=SEEDS):
    X=Xtr[UC].to_numpy(float); Xt=Xte[UC].to_numpy(float)
    tgt=np.log(ytr_iron)-c*np.log(ytr_time); pz=np.zeros(len(Xt))
    for s in seeds:
        m=CatBoostRegressor(depth=4,iterations=1100,learning_rate=.035,l2_leaf_reg=6,loss_function='RMSE',verbose=False,allow_writing_files=False,thread_count=8,random_seed=s)
        m.fit(X,tgt); pz+=m.predict(Xt)/len(seeds)
    return np.exp(pz+c*np.log(time_te))
t0=time.time()
# ---------- OOF ----------
oI_fam=np.load(W+r'\iron_surf_oof.npz')['cqa']
fT=np.load(W+r'\family_oof.npz')['fT']       # V3 time OOF = 0.03705
lat=np.zeros(n); c=0.35
for tr,va in KFold(5,shuffle=True,random_state=0).split(d):
    lat[va]=latent_pred(d.iloc[tr],yI[tr],yT[tr],d.iloc[va],fT[va],c)
print('OOF: family_cqa %.5f | latent_c%.2f %.5f | v3time %.5f  (%.0fs)'%(wm(yI,oI_fam),c,wm(yI,lat),wm(yT,fT),time.time()-t0),flush=True)
# 我们的stack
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
print('OOF: our_stack iron %.5f time %.5f'%(wm(yI,sI),wm(yT,sT)),flush=True)
# ---------- 最优权重(网格, 非负, 和为1) ----------
def best_w(mats,y):
    best=None
    for a in np.arange(0,1.001,0.05):
        for b in np.arange(0,1.001-a+1e-9,0.05):
            cc=1-a-b
            if cc<-1e-9: continue
            p=a*mats[0]+b*mats[1]+cc*mats[2]
            v=wm(y,p)
            if best is None or v<best[0]: best=(v,a,b,cc)
    return best
bI=best_w([oI_fam,lat,sI],yI); bT=best_w([fT,fT,sT],yT)
wI=(bI[1],bI[2],bI[3]); wT=(bT[1],bT[2],bT[3])
print('最优权重 iron: family %.2f latent %.2f our_stack %.2f -> %.5f'%(wI[0],wI[1],wI[2],bI[0]))
print('最优权重 time: family %.2f -> %.5f'%(wT[0]+wT[1],bT[0]))
print('==> 最终 OOF 估计分 %.3f'%(100-50*(bI[0]+bT[0])),flush=True)
# ---------- 全量重训 -> 测试预测 ----------
Xd=d; Xed=e
di,ri=family(Xd,yI,Xed,IF,surfs=(CQA,),res_w=0.9); iron_fam=0.90*ri+0.10*di
dt_,rt_=family(Xd,yT,Xed,TF,surfs=(CQA,),res_w=0.70,dep_res=2,it_res=1800,lr_res=.025,l2_res=20); time_v3=0.70*rt_+0.30*dt_
iron_lat=latent_pred(Xd,yI,yT,Xed,time_v3,c)
our=pd.read_csv(TE+r'\result.csv')
pI=wI[0]*iron_fam+wI[1]*iron_lat+wI[2]*our.pred_tap_iron.to_numpy(float)
pT=(wT[0]+wT[1])*time_v3+wT[2]*our.pred_tap_time_len.to_numpy(float)
pI=np.maximum(pI,1.0); pT=np.maximum(pT,1.0)
out=pd.DataFrame({'sample_id':tpl.sample_id.values,'pred_tap_iron':np.round(pI,8),'pred_tap_time_len':np.round(pT,8)})
csv=TE+r'\result_final.csv'; out.to_csv(csv,index=False,encoding='utf-8')
zp=r'D:\AI+钢铁\submit_v8_spline_latent.zip'
if os.path.exists(zp): os.remove(zp)
zz=zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED); zz.write(csv,'result.csv'); zz.close()
print(); print('已写 %s | %s (%d bytes)'%(csv,zp,os.path.getsize(zp)))
print('编号一致:',list(out.sample_id)==list(tpl.sample_id),'| 全正:',bool((out[['pred_tap_iron','pred_tap_time_len']]>0).all().all()))
print('sha256:',hashlib.sha256(open(zp,'rb').read()).hexdigest())
print(out.describe().T.round(2).to_string())
print('DONE',flush=True)

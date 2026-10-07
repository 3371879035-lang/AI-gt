# -*- coding: utf-8 -*-
"""对称 latent: 用铁量反解时长 (time = exp(g(log time - c log iron) + c log iron_pred))"""
import numpy as np, pandas as pd, warnings, time
warnings.filterwarnings('ignore')
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from catboost import CatBoostRegressor
W=r'D:\AI+钢铁\work'; TR=r'D:\AI+钢铁\复赛_train'
IF=['air_volume','oxygen','pig','total_press_diff','consumption','fuel_rate','furnace_throat_temp','hot_air_temp','all_quality','lower_press_diff','coal_rate','air_press_ratio']
TF=['total_press_diff','furnace_throat_temp','hot_air_temp','coal_rate','all_quality','air_press_ratio','spout_no']
UC=list(dict.fromkeys(IF+TF))
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
yI=d.tap_iron.to_numpy(float); yT=d.tap_time_len.to_numpy(float); n=len(d)
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
zf=np.load(W+r'\family_oof.npz'); fT=zf['fT']; fI=zf['fI']
z2=np.load(W+r'\famlat_tune.npz'); famlat_nosurf=z2['c0.35 res0.7 无曲面 ']
print('基准: V3 time %.5f | famlat(no surf) iron %.5f'%(wm(yT,fT),wm(yI,famlat_nosurf)))
SEEDS=[42,137,271]
def fam_struct(Xtr,ytr,Xte,cols,res_w=0.7,dep_res=2,it_res=1800,lr_res=.025,l2_res=20,seeds=SEEDS):
    X=Xtr[cols].to_numpy(float); Xt=Xte[cols].to_numpy(float); yy=np.log(ytr)
    st=SplineTransformer(n_knots=5,degree=3,include_bias=False); A=st.fit_transform(X); V=st.transform(Xt)
    sc=StandardScaler(); A=sc.fit_transform(A); V=sc.transform(V)
    main=Ridge(alpha=1.0).fit(A,yy); bt=main.predict(A); bv=main.predict(V)
    res=np.zeros(len(Xt)); dir_=np.zeros(len(Xt))
    for s in seeds:
        c_=CatBoostRegressor(depth=4,iterations=1100,learning_rate=.035,l2_leaf_reg=6,loss_function='RMSE',verbose=False,allow_writing_files=False,thread_count=8,random_seed=s)
        c_.fit(X,yy); dir_+=c_.predict(Xt)/len(seeds)
        r=CatBoostRegressor(depth=dep_res,iterations=it_res,learning_rate=lr_res,l2_leaf_reg=l2_res,loss_function='RMSE',verbose=False,allow_writing_files=False,thread_count=8,random_seed=s)
        r.fit(X,yy-bt); res+=(bv+r.predict(Xt))/len(seeds)
    return res_w*res+(1-res_w)*dir_
t0=time.time(); out={}
for c in [0.25,0.35,0.45]:
    o=np.zeros(n)
    for tr,va in KFold(5,shuffle=True,random_state=0).split(d):
        pz=fam_struct(d.iloc[tr],np.log(yT[tr])-c*np.log(yI[tr]),d.iloc[va],UC)
        o[va]=np.exp(pz+c*np.log(famlat_nosurf[va]))   # 用铁量OOF反解
    out['sym%.2f'%c]=o
    print('  对称latent c=%.2f -> time %.5f  (%.0fs)'%(c,wm(yT,o),time.time()-t0),flush=True)
np.savez(W+r'\sym_time.npz',**out)
# 与V3时长融合
print()
for k,o in out.items():
    best=None
    for w in np.arange(0,1.001,0.05):
        p=w*o+(1-w)*fT; v=wm(yT,p)
        if best is None or v<best[0]: best=(v,w)
    print('  V3 + %s: 最优 w=%.2f -> %.5f'%(k,best[1],best[0]))
print('DONE',flush=True)

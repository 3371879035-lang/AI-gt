# -*- coding: utf-8 -*-
"""补充 D: 细强度档 0.1/0.25 全类别 + threshold/smooth 的 0.5/1/2"""
import numpy as np, pandas as pd, json, time, sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0,r'D:\AI+钢铁\work')
from scipy.stats import norm
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import RidgeCV
import lightgbm as lgb
R=r'D:\AI+钢铁\复赛数据'
d=pd.read_csv(R+r'\复赛_train\train_samples.csv').merge(pd.read_csv(R+r'\复赛_train\train_features.csv'),on='sample_id')
C=[c for c in d.columns if c not in ('sample_id','tap_iron','tap_time_len')]
X=d[C].values.astype(float); mu,sd=X.mean(0),X.std(0); Xs=(X-mu)/sd
YI=d.tap_iron.values.astype(float); YT=d.tap_time_len.values.astype(float); n=len(X)
tau95=json.load(open(r'D:\AI+钢铁\work\strict_C.json',encoding='utf-8'))['tau95']
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
def fixed_dscore(yI,yT,seed=0,NF=4):
    kf=list(KFold(NF,shuffle=True,random_state=seed).split(X))
    pI=np.zeros(n); pT=np.zeros(n); nI=np.zeros(n); nT=np.zeros(n)
    for tr,va in kf:
        nI[va]=np.median(yI[tr]); nT[va]=np.median(yT[tr])
        m=lgb.LGBMRegressor(objective='mae',n_estimators=150,learning_rate=0.06,num_leaves=15,n_jobs=2,verbose=-1,random_state=0)
        m.fit(X[tr],yI[tr]); pI[va]=m.predict(X[va])
        m.fit(X[tr],yT[tr]); pT[va]=m.predict(X[va])
    return 100*0.5*((wm(yI,nI)-wm(yI,pI))+(wm(yT,nT)-wm(yT,pT)))
def make_signal(kind,rng):
    if kind=='linear': s=Xs@rng.normal(size=Xs.shape[1])
    elif kind=='monotone': s=np.tanh(Xs@rng.normal(size=Xs.shape[1]))
    elif kind=='interaction':
        i,j=rng.choice(Xs.shape[1],2,replace=False); s=Xs[:,i]*Xs[:,j]
    elif kind=='xor':
        i,j=rng.choice(Xs.shape[1],2,replace=False); s=np.sign(Xs[:,i])*np.sign(Xs[:,j])
    elif kind=='sparse_cubic':
        i=rng.choice(Xs.shape[1],3,replace=False); s=Xs[:,i[0]]*Xs[:,i[1]]*Xs[:,i[2]]
    elif kind=='subgroup':
        i,j=rng.choice(Xs.shape[1],2,replace=False); s=((np.abs(Xs[:,i])<0.7)&(np.abs(Xs[:,j])<0.7)).astype(float)
    elif kind=='threshold':
        i=rng.integers(Xs.shape[1]); s=(Xs[:,i]>np.quantile(Xs[:,i],0.75)).astype(float)
    else:
        i,j=rng.choice(Xs.shape[1],2,replace=False); s=np.sin(1.5*Xs[:,i])+0.5*Xs[:,j]**2
    return (s-s.mean())/(s.std()+1e-12)
def gen(s,rho,yb,rng):
    u=norm.cdf(rho*s+np.sqrt(max(0,1-rho**2))*rng.normal(size=n)); ys=np.sort(yb)
    return ys[np.clip((u*n).astype(int),0,n-1)], ys[np.clip((norm.cdf(rho*s)*n).astype(int),0,n-1)]
def orac(s,rho,yb,rng):
    y,po=gen(s,rho,yb,rng); return 100*0.5*(wm(y,np.full(n,np.median(y)))-wm(y,po))
def calib(s,tg,rng):
    lo,hi=0.0,0.995
    for _ in range(35):
        mid=(lo+hi)/2
        if orac(s,mid,YI,rng)+orac(s,mid,YT,rng)<tg: lo=mid
        else: hi=mid
    return (lo+hi)/2
kinds=['linear','monotone','interaction','xor','sparse_cubic','subgroup','threshold','smooth']
cells=[(k,t) for k in kinds for t in [0.1,0.25]]+[(k,t) for k in ['threshold','smooth'] for t in [0.5,1.0,2.0]]
NREP=25; rng=np.random.RandomState(77); out={}; t0=time.time()
for kind,tg in cells:
    s=make_signal(kind,rng); rho=calib(s,tg,rng); hits=0; ds=[]
    for rep in range(NREP):
        r2=np.random.RandomState(5000+rep); yI,_=gen(s,rho,YI,r2); yT,_=gen(s,rho,YT,r2)
        v=fixed_dscore(yI,yT); ds.append(v); hits+=(v>tau95)
    out['%s_%.2f'%(kind,tg)]=dict(rho=float(rho),hits=int(hits),n=NREP,power=hits/NREP,mean_dscore=float(np.mean(ds)),sd=float(np.std(ds)))
    print('%-14s target=%.2f rho=%.3f power=%.2f mean_dScore=%+.4f  (%.1f min)'%(kind,tg,rho,hits/NREP,np.mean(ds),(time.time()-t0)/60),flush=True)
json.dump(dict(tau95=tau95,NREP=NREP,power=out),open(r'D:\AI+钢铁\work\strict_D2.json','w'),ensure_ascii=False,indent=1)
print('DONE',flush=True)

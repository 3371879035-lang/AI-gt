# -*- coding: utf-8 -*-
"""HSIC 的功效校验: 对"公式型"信号(乘积/稀疏三次/光滑)能否检出 0.5 分、1.0 分的 oracle 增益"""
import numpy as np, pandas as pd, time, warnings
warnings.filterwarnings('ignore')
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import rbf_kernel, pairwise_distances
from scipy.stats import norm
R=r'D:\AI+钢铁\复赛数据'
d=pd.read_csv(R+r'\复赛_train\train_samples.csv').merge(pd.read_csv(R+r'\复赛_train\train_features.csv'),on='sample_id')
C=[c for c in d.columns if c not in ('sample_id','spout_no','tap_iron','tap_time_len')]
Xall=StandardScaler().fit_transform(d[C].values.astype(float))
YI=d.tap_iron.values.astype(float); YT=d.tap_time_len.values.astype(float)
rng0=np.random.RandomState(2024); idx=rng0.choice(len(Xall),1500,replace=False)
X=Xall[idx]; YI=YI[idx]; YT=YT[idx]; n=len(X)
def med(A):
    D=pairwise_distances(A); m=np.median(D[D>0]); return 1.0/(m*m+1e-12)
H=np.eye(n)-np.ones((n,n))/n
Kx=H@rbf_kernel(X,gamma=med(X))@H
def hsic(Yv):
    Ys=StandardScaler().fit_transform(np.asarray(Yv).reshape(n,-1))
    Ky=H@rbf_kernel(Ys,gamma=med(Ys))@H
    return np.sum(Kx*Ky)/n**2
def hsic_null(Yv,nperm=150,seed=3):
    r=np.random.RandomState(seed); out=[]
    Ys=StandardScaler().fit_transform(np.asarray(Yv).reshape(n,-1)); g=med(Ys)
    Ky=H@rbf_kernel(Ys,gamma=g)@H
    for _ in range(nperm):
        p=r.permutation(n); out.append(np.sum(Kx*Ky[np.ix_(p,p)])/n**2)
    return np.array(out)
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
def mk(kind,k):
    if kind=='product':
        i,j=rng0.choice(21,2,replace=False); s=X[:,i]*X[:,j]
    elif kind=='cubic':
        i=rng0.choice(21,3,replace=False); s=X[:,i[0]]*X[:,i[1]]*X[:,i[2]]
    else:
        i,j=rng0.choice(21,2,replace=False); s=np.sin(1.5*X[:,i])+0.5*X[:,j]**2
    return (s-s.mean())/(s.std()+1e-12)
def gen(s,rho,yb,r):
    u=norm.cdf(rho*s+np.sqrt(max(0,1-rho**2))*r.normal(size=n)); ys=np.sort(yb)
    return ys[np.clip((u*n).astype(int),0,n-1)], ys[np.clip((norm.cdf(rho*s)*n).astype(int),0,n-1)]
def orac(s,rho,yb,r):
    y,po=gen(s,rho,yb,r); return 100*0.5*(wm(y,np.full(n,np.median(y)))-wm(y,po))
def calib(s,tg,r):
    lo,hi=0.0,0.995
    for _ in range(35):
        m=(lo+hi)/2
        if orac(s,m,YI,r)+orac(s,m,YT,r)<tg: lo=m
        else: hi=m
    return (lo+hi)/2
t0=time.time()
print('--- 真实数据(无注入)的 HSIC ---',flush=True)
obs=hsic(np.c_[YI,YT]); nl=hsic_null(np.c_[YI,YT])
print('   HSIC=%.6f 零分布 %.6f+-%.6f  p=%.3f'%(obs,nl.mean(),nl.std(),(1+(nl>=obs).sum())/(1+len(nl))),flush=True)
print('--- 注入"公式型"信号后的 HSIC 检出率 (阈值=零分布95%分位) ---',flush=True)
for kind in ['product','cubic','smooth']:
    s=mk(kind,0)
    for tg in [0.25,0.5,1.0]:
        rho=calib(s,tg,rng0); hits=0; K=5
        for rep in range(K):
            rr=np.random.RandomState(900+rep)
            yI,_=gen(s,rho,YI,rr); yT,_=gen(s,rho,YT,rr)
            o=hsic(np.c_[yI,yT]); nn=hsic_null(np.c_[yI,yT],nperm=60,seed=rep)
            hits+= (o>np.percentile(nn,95))
        print('   %-8s oracle=%+.2f rho=%.3f  检出 %d/%d  (累计 %.1f min)'%(kind,tg,rho,hits,K,(time.time()-t0)/60),flush=True)

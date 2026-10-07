# -*- coding: utf-8 -*-
"""L1 最优堆叠权重 (直接最小化 sum|y-Pw|, 即 WMAPE 分子)"""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold
from scipy.optimize import nnls, linprog
W=r'D:\AI+钢铁\work'
z=np.load(W+r'\v2_bag_src.npz',allow_pickle=True)
mnames=list(z['models']); PI=z['PI']; PT=z['PT']; yI=z['yI']; yT=z['yT']; n=len(yI)
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
def fit_L1(P,y):
    k=y.shape[0]; A=np.c_[P.T,np.ones(k)]; nv=A.shape[1]
    c=np.r_[np.zeros(nv),np.ones(k)]
    A_ub=np.vstack([np.c_[-A,-np.eye(k)], np.c_[A,-np.eye(k)]])
    b_ub=np.r_[-y,y]
    r=linprog(c,A_ub=A_ub,b_ub=b_ub,bounds=[(0,None)]*(nv+k),method='highs')
    return r.x[:nv] if r.success else None
def cv_stack(P,y,method='l1',seed=1):
    kf=KFold(5,shuffle=True,random_state=seed); out=np.zeros(n)
    for tr,va in kf.split(P.T):
        A=np.c_[P[:,tr].T,np.ones(len(tr))]
        if method=='l1':
            w=fit_L1(P[:,tr],y[tr])
            if w is None:
                w,_=nnls(A,y[tr])
        else:
            w,_=nnls(A,y[tr])
        out[va]=np.c_[P[:,va].T,np.ones(len(va))]@w
    return out
print('基模型数 %d'%len(mnames))
tot=[0,0]
for nm,yv,P in [('iron',yI,PI),('time',yT,PT)]:
    a=cv_stack(P,yv,'nnls'); b=cv_stack(P,yv,'l1')
    print('  %-5s NNLS %.5f  ->  L1 %.5f   (改善 %.5f)'%(nm,wm(yv,a),wm(yv,b),wm(yv,a)-wm(yv,b)),flush=True)
    tot[0]+=wm(yv,a); tot[1]+=wm(yv,b)
print()
print('  综合: NNLS %.3f 分  ->  L1 %.3f 分   (+%.3f)'%(100-50*tot[0],100-50*tot[1],50*(tot[0]-tot[1])))

# -*- coding: utf-8 -*-
"""L1(直接最小化WMAPE)堆叠 vs NNLS(L2)  (修正版)"""
import numpy as np, warnings, time
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold
from scipy.optimize import linprog, nnls
W=r'D:\AI+钢铁\work'
z=np.load(W+r'\v2_bag_src.npz',allow_pickle=True)
mnames=list(z['models']); PI=z['PI']; PT=z['PT']; yI=z['yI']; yT=z['yT']; n=len(yI)
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
def fit_l1(P,y):
    k,m=P.shape
    c=np.r_[np.zeros(k+1), np.ones(m)]
    Pn=P.T
    A1=np.hstack([-Pn, -np.ones((m,1)), -np.eye(m)])
    A2=np.hstack([ Pn,  np.ones((m,1)), -np.eye(m)])
    A=np.vstack([A1,A2]); bb=np.r_[-y,y]
    bounds=[(0,None)]*k+[(None,None)]+[(0,None)]*m
    r=linprog(c,A_ub=A,b_ub=bb,bounds=bounds,method='highs')
    return r.x[:k], r.x[k]
def cv_l1(P,y,seed=1):
    kf=KFold(5,shuffle=True,random_state=seed); out=np.zeros(n)
    for tr,va in kf.split(y):
        w,b=fit_l1(P[:,tr],y[tr]); out[va]=P[:,va].T@w+b
    return out
def cv_l2(P,y,seed=1):
    kf=KFold(5,shuffle=True,random_state=seed); out=np.zeros(n)
    for tr,va in kf.split(y):
        w,_=nnls(np.c_[P[:,tr].T,np.ones(len(tr))],y[tr]); out[va]=np.c_[P[:,va].T,np.ones(len(va))]@w
    return out
t0=time.time(); res={}
for nm,y,P in [('iron',yI,PI),('time',yT,PT)]:
    l2=cv_l2(P,y); l1=cv_l1(P,y); res[nm]=(l1,l2)
    print('%-5s NNLS(L2) %.5f -> L1最优 %.5f  改善 %+.5f  (%.0fs)'%(nm,wm(y,l2),wm(y,l1),wm(y,l2)-wm(y,l1),time.time()-t0),flush=True)
print()
print('组合: L2堆叠 %.3f  ->  L1堆叠 %.3f'%(100-50*(wm(yI,res['iron'][1])+wm(yT,res['time'][1])),100-50*(wm(yI,res['iron'][0])+wm(yT,res['time'][0]))))
# 最终权重(全量OOF)
wI,bI=fit_l1(PI,yI); wT,bT=fit_l1(PT,yT)
print('iron top权重:',', '.join('%s=%.3f'%(mnames[k],wI[k]) for k in np.argsort(-wI)[:6] if wI[k]>1e-4))
print('time top权重:',', '.join('%s=%.3f'%(mnames[k],wT[k]) for k in np.argsort(-wT)[:6] if wT[k]>1e-4))
np.savez(W+r'\v2_l1w.npz',wI=wI,bI=bI,wT=wT,bT=bT)

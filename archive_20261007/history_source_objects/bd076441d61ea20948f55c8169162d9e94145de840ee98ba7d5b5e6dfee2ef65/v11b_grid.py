# -*- coding: utf-8 -*-
"""V11b: (1) time分支 gamma/alpha/pair_weight 细网格 (2) 加入我们的样条family latent 作第三lineage"""
import sys, numpy as np, pandas as pd, warnings, time, os
warnings.filterwarnings('ignore')
from scipy.linalg import cho_factor, cho_solve
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, r'D:\AI+钢铁\work\gpt_repo\work\parallel_rsi_v10_20260923\code')
from core import read_train, metrics, TC, UC
W=r'D:\AI+钢铁\work'
D=read_train(W+r'\gpt_repo\work\round2_v2_20260922_96.2534\data')
y=D[['tap_iron','tap_time_len']].to_numpy(float); n=len(D)
cache=np.load(W+r'\anchor_cache.npz')
def make_K(X,Z,g,pair=None,pw=0.):
    K=np.zeros((len(X),len(Z)))
    for j in range(X.shape[1]): K+=np.exp(-g[j]*(X[:,j,None]-Z[None,:,j])**2)
    K/=X.shape[1]
    if pair is not None and pw:
        A=np.exp(-g[pair[0]]*(X[:,pair[0],None]-Z[None,:,pair[0]])**2)
        B=np.exp(-g[pair[1]]*(X[:,pair[1],None]-Z[None,:,pair[1]])**2)
        K+=pw*A*B
    return K
def krr_fit(X,yv,g,alpha,pair=None,pw=0.):
    m=yv.mean(); K=make_K(X,X,g,pair,pw); K.flat[::len(K)+1]+=alpha
    return (m,X,g,pair,pw,cho_solve(cho_factor(K,lower=True,check_finite=False),yv-m,check_finite=False))
def krr_pred(mod,Xn): m,X,g,pair,pw,c=mod; return m+make_K(Xn,X,g,pair,pw)@c
def time_oof(seed,gamma,alpha,pw):
    o=np.zeros(n); pair=[TC.index('coal_rate'),TC.index('all_quality')]
    for k in range(5):
        tr=cache['s%d_f%d_tr'%(seed,k)]; va=cache['s%d_f%d_va'%(seed,k)]
        Dtr=D.iloc[tr].reset_index(drop=True)
        sc=StandardScaler().fit(Dtr[TC].to_numpy(float))
        X=sc.transform(Dtr[TC].to_numpy(float)); Xv=sc.transform(D.iloc[va][TC].to_numpy(float))
        yv=np.log(Dtr.tap_time_len.to_numpy(float))
        g=np.full(len(TC),gamma)
        o[va]=np.exp(krr_pred(krr_fit(X,yv,g,alpha,pair,pw),Xv))
    return o
t0=time.time()
print('=== (1) time 分支细网格 (基线: g=1.0 a=0.03 pw=0.25 -> 0.03643/0.03638) ===',flush=True)
best=[]
for seed in (0,99):
    V7A=np.zeros((n,2))
    for k in range(5): V7A[cache['s%d_f%d_va'%(seed,k)]]=cache['s%d_f%d_V7A'%(seed,k)]
    row=[]
    for g in (0.5,0.75,1.0,1.5,2.0):
        for a in (0.01,0.02,0.03,0.05):
            for pw in (0.15,0.25,0.35):
                tr_=time_oof(seed,g,a,pw)
                tp=.25*V7A[:,1]+.75*tr_
                w=np.abs(y[:,1]-tp).sum()/np.abs(y[:,1]).sum()
                row.append((w,g,a,pw))
    row.sort()
    print('  seed%d Top6:'%seed)
    for w,g,a,pw in row[:6]:
        print('     g=%.2f a=%.2f pw=%.2f -> WMAPE_time %.5f'%(g,a,pw,w))
    best.append(row)
    print('  用时 %.0fs'%(time.time()-t0),flush=True)
np.savez(W+r'\v11b_grid.npz',s0=np.array(best[0]),s99=np.array(best[1]))
print('DONE',flush=True)

# -*- coding: utf-8 -*-
"""V11 实验: ARD 加法核 vs 基线, 双折集验证 (Time + 两条 latent)"""
import sys, numpy as np, pandas as pd, warnings, time
warnings.filterwarnings('ignore')
from scipy.linalg import cho_factor, cho_solve
sys.path.insert(0, r'D:\AI+钢铁\work\gpt_repo\work\parallel_rsi_v10_20260923\code')
from core import read_train, metrics, IC, TC, UC
D=read_train(r'D:\AI+钢铁\work\gpt_repo\work\round2_v2_20260922_96.2534\data')
y=D[['tap_iron','tap_time_len']].to_numpy(float); n=len(D)
cache=np.load(r'D:\AI+钢铁\work\anchor_cache.npz')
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
def tune_ard(X,yv,pair,pw,alpha,sub=800,passes=3,grid=(0.25,0.5,1.0,2.0,4.0),seed=0):
    rng=np.random.RandomState(seed); idx=np.sort(rng.choice(len(X),min(sub,len(X)),replace=False))
    Xs,ys=X[idx],yv[idx]; g=np.ones(X.shape[1])
    def lml(gg):
        K=make_K(Xs,Xs,gg,pair,pw); K.flat[::len(K)+1]+=alpha
        try: L=cho_factor(K,lower=True,check_finite=False)
        except Exception: return -1e18
        yc=ys-ys.mean(); a=cho_solve(L,yc,check_finite=False)
        return -0.5*yc@a-np.sum(np.log(np.diag(L[0])))
    for _ in range(passes):
        for j in range(X.shape[1]):
            cur=lml(g); bg=g[j]
            for gv in grid:
                t=g.copy(); t[j]=gv
                if lml(t)>cur: cur=lml(t); bg=gv
            g[j]=bg
    return g
t0=time.time(); RES={}
for seed in (0,99):
    V7A=np.zeros((n,2))
    for k in range(5): V7A[cache['s%d_f%d_va'%(seed,k)]]=cache['s%d_f%d_V7A'%(seed,k)]
    raw={}
    for tag,cols,tidx,c,alpha,pn,pw in [('time',TC,1,0.,0.03,('coal_rate','all_quality'),0.25),
                                        ('i35',UC,0,.35,0.3,None,0.),
                                        ('i50',UC,0,.50,0.3,None,0.)]:
        pair=[cols.index(x) for x in pn] if pn else None
        for ard in (False,True):
            o=np.zeros(n)
            for k in range(5):
                tr=cache['s%d_f%d_tr'%(seed,k)]; va=cache['s%d_f%d_va'%(seed,k)]
                Dtr=D.iloc[tr].reset_index(drop=True)
                X=Dtr[cols].to_numpy(float); Xv=D.iloc[va][cols].to_numpy(float)
                yv=np.log(Dtr.tap_iron.to_numpy(float) if tidx==0 else Dtr.tap_time_len.to_numpy(float))
                if c: yv=yv-c*np.log(Dtr.tap_time_len.to_numpy(float))
                g=tune_ard(X,yv,pair,pw,alpha) if ard else np.ones(len(cols))
                o[va]=krr_pred(krr_fit(X,yv,g,alpha,pair,pw),Xv)
                raw[tag+('_ard' if ard else '_base')]=o
            print('    seed%d %-10s ard=%d done %.0fs'%(seed,tag,ard,time.time()-t0),flush=True)
    def comb(tkey,i35key,i50key):
        tp=.25*V7A[:,1]+.75*raw[tkey]
        r35=np.exp(raw[i35key]+.35*np.log(tp)); r50=np.exp(raw[i50key]+.50*np.log(tp))
        return np.column_stack([.5*V7A[:,0]+.5*np.sqrt(r35*r50),tp])
    for name,args in [('V9式(单c35)',('time_base','i35_base','i35_base')),
                      ('V10(基线)',('time_base','i35_base','i50_base')),
                      ('V11(ARD)',('time_ard','i35_ard','i50_ard')),
                      ('混合A(ARD time+基线latent)',('time_ard','i35_base','i50_base')),
                      ('混合B(基线time+ARD latent)',('time_base','i35_ard','i50_ard'))]:
        p=comb(*args); m=metrics(y,p)
        print('  seed%d %-28s iron %.5f time %.5f -> %.4f'%(seed,name,m['wmape_iron'],m['wmape_time'],m['score']),flush=True)
np.savez(r'D:\AI+钢铁\work\v11_raw.npz',**{k:v for k,v in RES.items()})
print('DONE',flush=True)

# -*- coding: utf-8 -*-
"""V11 修正2: 特征标准化 + ARD加法核 vs 基线 (双折集)"""
import sys, numpy as np, pandas as pd, warnings, time, os
warnings.filterwarnings('ignore')
from scipy.linalg import cho_factor, cho_solve
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, r'D:\AI+钢铁\work\gpt_repo\work\parallel_rsi_v10_20260923\code')
from core import read_train, metrics, IC, TC, UC
W=r'D:\AI+钢铁\work'
D=read_train(W+r'\gpt_repo\work\round2_v2_20260922_96.2534\data')
y=D[['tap_iron','tap_time_len']].to_numpy(float); n=len(D)
cache=np.load(W+r'\anchor_cache.npz')
OUT=W+r'\v11_raw3.npz'; raw={}
if os.path.exists(OUT):
    zz=np.load(OUT); raw={k:zz[k] for k in zz.files}; print('载入已有:',list(raw.keys()),flush=True)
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
def tune_ard(X,yv,pair,pw,alpha,sub=700,passes=2,grid=(0.25,0.5,1.0,2.0,4.0),seed=0):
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
                t=g.copy(); t[j]=gv; v=lml(t)
                if v>cur: cur=v; bg=gv
            g[j]=bg
    return g
t0=time.time()
BR=[('time',TC,1,0.,0.03,('coal_rate','all_quality'),0.25),('i35',UC,0,.35,0.3,None,0.),('i50',UC,0,.50,0.3,None,0.)]
for seed in (0,99):
    for tag,cols,tidx,c,alpha,pn,pw in BR:
        pair=[cols.index(x) for x in pn] if pn else None
        for ard in (False,True):
            key='s%d_%s_%s'%(seed,tag,'ard' if ard else 'base')
            if key in raw: continue
            o=np.zeros(n)
            for k in range(5):
                tr=cache['s%d_f%d_tr'%(seed,k)]; va=cache['s%d_f%d_va'%(seed,k)]
                Dtr=D.iloc[tr].reset_index(drop=True)
                Xraw=Dtr[cols].to_numpy(float); Xvraw=D.iloc[va][cols].to_numpy(float)
                sc=StandardScaler().fit(Xraw); X=sc.transform(Xraw); Xv=sc.transform(Xvraw)
                yv=np.log(Dtr.tap_iron.to_numpy(float) if tidx==0 else Dtr.tap_time_len.to_numpy(float))
                if c: yv=yv-c*np.log(Dtr.tap_time_len.to_numpy(float))
                g=tune_ard(X,yv,pair,pw,alpha) if ard else np.ones(len(cols))
                p=krr_pred(krr_fit(X,yv,g,alpha,pair,pw),Xv)
                o[va]=np.exp(p) if tidx==1 else p
            raw[key]=o; np.savez(OUT,**raw)
            print('  %-22s %.0fs'%(key,time.time()-t0),flush=True)
print(); print('=== 结果 ===',flush=True)
for seed in (0,99):
    V7A=np.zeros((n,2))
    for k in range(5): V7A[cache['s%d_f%d_va'%(seed,k)]]=cache['s%d_f%d_V7A'%(seed,k)]
    def comb(tk,i35k,i50k):
        tp=.25*V7A[:,1]+.75*raw['s%d_time_%s'%(seed,tk)]
        r35=np.exp(raw['s%d_i35_%s'%(seed,i35k)]+.35*np.log(tp))
        r50=np.exp(raw['s%d_i50_%s'%(seed,i50k)]+.50*np.log(tp))
        return np.column_stack([.5*V7A[:,0]+.5*np.sqrt(r35*r50),tp])
    m7=metrics(y,V7A); print('  seed%-3d V7A(基线)              iron %.5f time %.5f -> %.4f'%(seed,m7['wmape_iron'],m7['wmape_time'],m7['score']),flush=True)
    for name,args in [('V10(Gamma=1基线)',('base','base','base')),('V11(全ARD)',('ard','ard','ard')),
                      ('A(仅ARD-time)',('ard','base','base')),('B(仅ARD-latent)',('base','ard','ard'))]:
        p=comb(*args); m=metrics(y,p)
        print('  seed%-3d %-22s iron %.5f time %.5f -> %.4f  (ΔvsV7A %+.4f)'%(seed,name,m['wmape_iron'],m['wmape_time'],m['score'],m['score']-m7['score']),flush=True)
print('DONE',flush=True)

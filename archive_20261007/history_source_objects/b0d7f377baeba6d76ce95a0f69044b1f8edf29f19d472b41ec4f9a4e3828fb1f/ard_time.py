# -*- coding: utf-8 -*-
"""ARD 加法核搜索: 每特征独立 gamma, 用折内子样本的边缘似然坐标下降调参"""
import sys, numpy as np, pandas as pd, warnings, time
warnings.filterwarnings('ignore')
from scipy.linalg import cho_factor, cho_solve
sys.path.insert(0, r'D:\AI+钢铁\work\gpt_repo\work\parallel_rsi_v10_20260923\code')
from core import read_train, metrics, IC, TC, UC
DATA=r'D:\AI+钢铁\work\gpt_repo\work\round2_v2_20260922_96.2534\data'
D=read_train(DATA); y=D[['tap_iron','tap_time_len']].to_numpy(float)
cache=np.load(r'D:\AI+钢铁\work\anchor_cache.npz')
def make_K(X,Z,g,idx=None,pair=None,pw=0.):
    K=np.zeros((len(X),len(Z)))
    js=idx if idx is not None else range(X.shape[1])
    for j in js: K+=np.exp(-g[j]*(X[:,j,None]-Z[None,:,j])**2)
    K/=len(list(js))
    if pair is not None and pw:
        A=np.exp(-g[pair[0]]*(X[:,pair[0],None]-Z[None,:,pair[0]])**2)
        B=np.exp(-g[pair[1]]*(X[:,pair[1],None]-Z[None,:,pair[1]])**2)
        K+=pw*A*B
    return K
def krr_fit(X,yv,g,alpha,idx=None,pair=None,pw=0.):
    m=yv.mean(); K=make_K(X,X,g,idx,pair,pw); K.flat[::len(K)+1]+=alpha
    return (m,X,g,idx,pair,pw,cho_solve(cho_factor(K,lower=True,check_finite=False),yv-m,check_finite=False))
def krr_pred(mod,Xn): m,X,g,idx,pair,pw,c=mod; return m+make_K(Xn,X,g,idx,pair,pw)@c
def tune_ard(X,yv,pair,pw,alpha,g0=1.0,sub=800,passes=3,grid=(0.25,0.5,1.0,2.0,4.0),seed=0):
    rng=np.random.RandomState(seed); idx=np.sort(rng.choice(len(X),min(sub,len(X)),replace=False))
    Xs,ys=X[idx],yv[idx]; g=np.full(X.shape[1],g0)
    def lml(gg):
        K=make_K(Xs,Xs,gg,None,pair,pw); K.flat[::len(K)+1]+=alpha
        try: L=cho_factor(K,lower=True,check_finite=False)
        except Exception: return -1e18
        yc=ys-ys.mean(); a=cho_solve(L,yc,check_finite=False)
        return -0.5*yc@a-0.5*2*np.sum(np.log(np.diag(L[0])))
    for p in range(passes):
        for j in range(X.shape[1]):
            cur=lml(g); best=(cur,g[j])
            for gv in grid:
                t=g.copy(); t[j]=gv; v=lml(t)
                if v>best[0]: best=(v,gv)
            g[j]=best[1]
    return g
def run(name,cols,target_idx,c,alpha,pair_names,pw,ard=True,seeds=(0,99),g0=1.0):
    res={}
    for seed in seeds:
        oof=np.zeros(len(D)); t0=time.time()
        for k in range(5):
            tr=cache['s%d_f%d_tr'%(seed,k)]; va=cache['s%d_f%d_va'%(seed,k)]
            Dtr=D.iloc[tr].reset_index(drop=True)
            X=Dtr[cols].to_numpy(float); Xv=D.iloc[va][cols].to_numpy(float)
            yv=np.log(Dtr.tap_iron.to_numpy(float) if target_idx==0 else Dtr.tap_time_len.to_numpy(float))
            if c: yv=yv-c*np.log(Dtr.tap_time_len.to_numpy(float))
            pair=[cols.index(pn) for pn in pair_names] if pair_names else None
            g=(tune_ard(X,yv,pair,pw,alpha,g0=g0) if ard else np.full(len(cols),g0))
            mod=krr_fit(X,yv,g,alpha,pair=pair,pw=pw)
            pv=krr_pred(mod,Xv)
            base=cache['s%d_f%d_V7A'%(seed,k)]
            if c:
                tp=.25*base[:,1]+.75*krr_time if False else None
            oof[va]=pv
        # 这里只算 latent 或 time 的原始输出, 融合在外面做
        res[seed]=oof
        print('   [%s] seed%d 完成 %.0fs'%(name,seed,time.time()-t0),flush=True)
    return res
if __name__=='__main__':
    # 简化: 先只跑 time 分支的 ARD (最直接的提升点)
    print('=== Time 分支: 基线(gamma=1) vs ARD ===',flush=True)
    t0=time.time()
    for tag,ard in [('base_g1',False),('ard',True)]:
        for seed in (0,99):
            o=np.zeros(len(D))
            for k in range(5):
                tr=cache['s%d_f%d_tr'%(seed,k)]; va=cache['s%d_f%d_va'%(seed,k)]
                Dtr=D.iloc[tr].reset_index(drop=True)
                X=Dtr[TC].to_numpy(float); Xv=D.iloc[va][TC].to_numpy(float)
                yv=np.log(Dtr.tap_time_len.to_numpy(float))
                pair=[TC.index('coal_rate'),TC.index('all_quality')]
                g=(tune_ard(X,yv,pair,0.25,0.03) if ard else np.full(len(TC),1.0))
                mod=krr_fit(X,yv,g,0.03,pair=pair,pw=0.25)
                o[va]=np.exp(krr_pred(mod,Xv))
            base_oof=np.concatenate([cache['s%d_f%d_V7A'%(seed,k)] for k in range(5)]) if False else None
            # 组装 V7A OOF 与 V10 基线
            V7A=np.zeros((len(D),2))
            for k in range(5): V7A[cache['s%d_f%d_va'%(seed,k)]]=cache['s%d_f%d_V7A'%(seed,k)]
            t_raw=o
            for w in [0.75]:
                tp=.25*V7A[:,1]+.75*t_raw
                m=metrics(y,np.column_stack([V7A[:,0],tp]))
                print('  %-8s seed%d  time权重%.2f -> WMAPE_time %.5f  (综合 %.4f)  [%.0fs]'%(tag,seed,w,m['wmape_time'],m['score'],time.time()-t0),flush=True)

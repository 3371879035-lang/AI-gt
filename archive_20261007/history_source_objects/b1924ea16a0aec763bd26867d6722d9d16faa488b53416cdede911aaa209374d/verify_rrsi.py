# -*- coding: utf-8 -*-
"""独立复核 RRSI 晋升候选 (全新代码路径, 逐折)"""
import sys, numpy as np, warnings, time
warnings.filterwarnings('ignore')
from scipy.linalg import cho_factor, cho_solve
from sklearn.preprocessing import StandardScaler
sys.path.insert(0,r'D:\AI+钢铁\work\gpt_repo\work\parallel_rsi_v10_20260923\code')
from core import read_train, metrics, TC, UC
W=r'D:\AI+钢铁\work'
D=read_train(W+r'\gpt_repo\work\round2_v2_20260922_96.2534\data'); y=D[['tap_iron','tap_time_len']].to_numpy(float); n=len(D)
cache=np.load(W+r'\anchor_cache.npz')
def k1(X,Z,gi,kind):
    d2=(X[:,None,:]-Z[None,:,:])**2
    if kind=='rbf': return np.exp(-gi*d2[:,:,0])
    if kind=='lap': return np.exp(-np.sqrt(gi)*np.sqrt(d2[:,:,0]+1e-12))
    return (1+gi*d2[:,:,0]/2)**(-2)
def addk(X,Z,g,kind):
    K=0
    for j in range(X.shape[1]): K=K+k1(X[:,j:j+1],Z[:,j:j+1],g,kind)
    return K/X.shape[1]
def time_oof(seed,kind,gamma,alpha,pw):
    cols=TC; o=np.zeros(n)
    i=cols.index('coal_rate'); j=cols.index('all_quality')
    for kk in range(5):
        tr=cache['s%d_f%d_tr'%(seed,kk)]; va=cache['s%d_f%d_va'%(seed,kk)]
        Dtr=D.iloc[tr].reset_index(drop=True)
        sc=StandardScaler().fit(Dtr[cols].to_numpy(float))
        X=sc.transform(Dtr[cols].to_numpy(float)); Xv=sc.transform(D.iloc[va][cols].to_numpy(float))
        yv=np.log(Dtr.tap_time_len.to_numpy(float))
        K=addk(X,X,gamma,kind)+alpha*np.eye(len(X))+pw*k1(X[:,i:i+1],X[:,i:i+1],gamma,kind)*k1(X[:,j:j+1],X[:,j:j+1],gamma,kind)
        co=cho_solve(cho_factor(K,lower=True,check_finite=False),yv-yv.mean(),check_finite=False)
        Kb=addk(Xv,X,gamma,kind)+pw*k1(Xv[:,i:i+1],X[:,i:i+1],gamma,kind)*k1(Xv[:,j:j+1],X[:,j:j+1],gamma,kind)
        o[va]=np.exp(yv.mean()+Kb@co)
    return o
raw=np.load(W+r'\v11_raw3.npz')
CANDS=[('V10基线','rbf',1.0,0.03,0.25,0.75),
       ('LAP γ1.563 α.0107 w.874','lap',1.5629245939080116,0.010715996826942666,0.25,0.8741759816167656),
       ('RQ γ.590 α.0129 pw.35 w.794','rq',0.5899004599521844,0.012887146784276693,0.35,0.7935618851877073)]
t0=time.time()
for name,kind,g,a,pw,bw in CANDS:
    print('=== %s ==='%name)
    for seed in (0,99):
        V7A=np.zeros((n,2))
        for k in range(5): V7A[cache['s%d_f%d_va'%(seed,k)]]=cache['s%d_f%d_V7A'%(seed,k)]
        tr_=time_oof(seed,kind,g,a,pw)
        tp=bw*V7A[:,1]+(1-bw)*tr_
        z35=raw['s%d_i35_base'%seed]; z50=raw['s%d_i50_base'%seed]
        r35=np.exp(z35+0.35*np.log(tp)); r50=np.exp(z50+0.50*np.log(tp))
        iron=.5*V7A[:,0]+.5*np.sqrt(r35*r50)
        m=metrics(y,np.column_stack([iron,tp]))
        fg=[]
        for k in range(5):
            va=cache['s%d_f%d_va'%(seed,k)]
            sb=100-50*sum(np.abs(y[va]-np.column_stack([V7A[:,0],0.75*V7A[:,1]+0.25*raw['s%d_time_base'%seed]])[va]).sum(0)/np.abs(y[va]).sum(0))
            sn=100-50*sum(np.abs(y[va]-np.column_stack([iron,tp])[va]).sum(0)/np.abs(y[va]).sum(0))
            fg.append(sn-sb)
        print('   seed%d: iron %.5f time %.5f -> %.4f | 逐折增益 %s'%(seed,m['wmape_iron'],m['wmape_time'],m['score'],['%+.3f'%x for x in fg]),flush=True)
print('用时 %.0fs'%(time.time()-t0))

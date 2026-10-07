# -*- coding: utf-8 -*-
"""残差考古: 在V10的OOF残差上穷举所有 二元/三元 交互, 找下一个结构项"""
import sys, numpy as np, pandas as pd, warnings, time, itertools
warnings.filterwarnings('ignore')
from scipy.linalg import cho_factor, cho_solve
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, r'D:\AI+钢铁\work\gpt_repo\work\parallel_rsi_v10_20260923\code')
from core import read_train, metrics, IC, TC, UC
W=r'D:\AI+钢铁\work'
D=read_train(W+r'\gpt_repo\work\round2_v2_20260922_96.2534\data')
y=D[['tap_iron','tap_time_len']].to_numpy(float); n=len(D)
cache=np.load(W+r'\anchor_cache.npz'); raw=np.load(W+r'\v11_raw3.npz')
V7A=np.zeros((n,2))
for k in range(5): V7A[cache['s0_f%d_va'%k]]=cache['s0_f%d_V7A'%k]
tp=.25*V7A[:,1]+.75*raw['s0_time_base']
r35=np.exp(raw['s0_i35_base']+.35*np.log(tp)); r50=np.exp(raw['s0_i50_base']+.50*np.log(tp))
iron=.5*V7A[:,0]+.5*np.sqrt(r35*r50)
print('V10 OOF: iron %.5f time %.5f -> %.4f'%(np.abs(y[:,0]-iron).sum()/y[:,0].sum(),np.abs(y[:,1]-tp).sum()/y[:,1].sum(),metrics(y,np.column_stack([iron,tp]))['score']))
def wm1(a,b): return np.abs(a-b).sum()/np.abs(a).sum()
def resid_search(target_name,resid,cols,K=6):
    """在残差上穷举 2元/3元 组合, 用KRR拟合, 5折评估能解释多少"""
    Xall=D[cols].to_numpy(float)
    combos=[c for r in (2,3) for c in itertools.combinations(range(len(cols)),r)]
    out=[]
    for combo in combos:
        X=Xall[:,list(combo)]
        corr=np.zeros(n)
        for k in range(5):
            tr=cache['s0_f%d_tr'%k]; va=cache['s0_f%d_va'%k]
            sc=StandardScaler().fit(X[tr]); A=sc.transform(X[tr]); B=sc.transform(X[va])
            Kx=np.exp(-((A[:,None,:]-A[None,:,:])**2).sum(-1)/len(combo))
            Kx.flat[::len(Kx)+1]+=1.0
            co=cho_solve(cho_factor(Kx,lower=True,check_finite=False),resid[tr]-resid[tr].mean(),check_finite=False)
            Kb=np.exp(-((B[:,None,:]-A[None,:,:])**2).sum(-1)/len(combo))
            corr[va]=resid[tr].mean()+Kb@co
        # 用残差修正后 WMAPE 的改善
        base=wm1(resid,np.zeros(n))
        new=wm1(resid,corr)
        out.append((base-new,combo))
        if len(out)%15==0: print('    %s 已评估 %d/%d'%(target_name,len(out),len(combos)),flush=True)
    out.sort(reverse=True,key=lambda z:z[0])
    print()
    print('  === %s 残差考古 Top8 (可解释比例) ==='%target_name)
    for gain,combo in out[:8]:
        print('     %-45s 改善 %+.5f'%(' x '.join(cols[c] for c in combo),gain))
    return out
t0=time.time()
resT=y[:,1]-tp
o1=resid_search('TIME',resT,TC)
print('  用时 %.0fs'%(time.time()-t0),flush=True)
resI=y[:,0]-iron
o2=resid_search('IRON',resI,IC)
print('  总用时 %.0fs'%(time.time()-t0))
import pickle; pickle.dump({'time':o1,'iron':o2},open(W+r'\resid_arch.pkl','wb'))
print('DONE',flush=True)

# -*- coding: utf-8 -*-
"""RRSI 修正版: 正确混合公式 (tp = (1-w)*V7A + w*kernel), 缓存latent加速"""
import sys, os, json, time, numpy as np, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0,r'D:\AI+钢铁\work\rrsi')
import dreamrsi as DR
from scipy.linalg import cho_factor, cho_solve
from sklearn.preprocessing import StandardScaler
W=r'D:\AI+钢铁\work'
cache=np.load(W+r'\anchor_cache.npz'); RAW=np.load(W+r'\v11_raw3.npz')
sys.path.insert(0,r'D:\AI+钢铁\work\gpt_repo\work\parallel_rsi_v10_20260923\code')
from core import read_train, metrics, TC, UC
D=read_train(W+r'\gpt_repo\work\round2_v2_20260922_96.2534\data')
y=D[['tap_iron','tap_time_len']].to_numpy(float); n=len(D)
V7A={}
for seed in (0,99):
    A=np.zeros((n,2))
    for k in range(5): A[cache['s%d_f%d_va'%(seed,k)]]=cache['s%d_f%d_V7A'%(seed,k)]
    V7A[seed]=A
def k1(X,Z,gi,kind):
    d2=(X[:,None,:]-Z[None,:,:])**2
    if kind=='rbf': return np.exp(-gi*d2[:,:,0])
    if kind=='lap': return np.exp(-np.sqrt(gi)*np.sqrt(d2[:,:,0]+1e-12))
    return (1+gi*d2[:,:,0]/2)**(-2)
def addk(X,Z,g,kind):
    K=0
    for j in range(X.shape[1]): K=K+k1(X[:,j:j+1],Z[:,j:j+1],g,kind)
    return K/X.shape[1]
def time_oof(seed,kind,g,alpha,pw):
    cols=TC; o=np.zeros(n); i=cols.index('coal_rate'); j=cols.index('all_quality')
    for kk in range(5):
        tr=cache['s%d_f%d_tr'%(seed,kk)]; va=cache['s%d_f%d_va'%(seed,kk)]
        Dtr=D.iloc[tr].reset_index(drop=True)
        sc=StandardScaler().fit(Dtr[cols].to_numpy(float))
        X=sc.transform(Dtr[cols].to_numpy(float)); Xv=sc.transform(D.iloc[va][cols].to_numpy(float))
        yv=np.log(Dtr.tap_time_len.to_numpy(float))
        K=addk(X,X,g,kind)+alpha*np.eye(len(X))+pw*k1(X[:,i:i+1],X[:,i:i+1],g,kind)*k1(X[:,j:j+1],X[:,j:j+1],g,kind)
        co=cho_solve(cho_factor(K,lower=True,check_finite=False),yv-yv.mean(),check_finite=False)
        Kb=addk(Xv,X,g,kind)+pw*k1(Xv[:,i:i+1],X[:,i:i+1],g,kind)*k1(Xv[:,j:j+1],X[:,j:j+1],g,kind)
        o[va]=np.exp(yv.mean()+Kb@co)
    return o
def assemble(seed,spec):
    V=V7A[seed]
    tspec={'gamma':1.,'alpha':0.03,'pair_weight':0.25,'kernel':'rbf'}
    if spec.get('family')=='time_kernel': tspec.update({k:spec[k] for k in ('gamma','alpha','pair_weight','kernel') if k in spec})
    tr_=time_oof(seed,tspec['kernel'],tspec['gamma'],tspec['alpha'],tspec['pair_weight'])
    w=spec.get('blend_w',0.75)                    # ★ w = kernel 权重
    tp=(1-w)*V[:,1]+w*tr_
    z35=RAW['s%d_i35_base'%seed]; z50=RAW['s%d_i50_base'%seed]
    r35=np.exp(z35+0.35*np.log(tp)); r50=np.exp(z50+0.50*np.log(tp))
    return np.column_stack([.5*V[:,0]+.5*np.sqrt(r35*r50),tp])
BASE={0:assemble(0,{}),99:assemble(99,{})}
print('修正后基线: seed0 %.4f | seed99 %.4f  (V10 期望 96.3400/96.3373)'%(
    metrics(y,BASE[0])['score'],metrics(y,BASE[99])['score']),flush=True)
def deploy(spec):
    gains={}
    for seed in (0,99):
        new=assemble(seed,spec); b=BASE[seed]
        fg=[]
        for k in range(5):
            va=cache['s%d_f%d_va'%(seed,k)]
            sb=100-50*sum(np.abs(y[va]-b[va]).sum(0)/np.abs(y[va]).sum(0))
            sn=100-50*sum(np.abs(y[va]-new[va]).sum(0)/np.abs(y[va]).sum(0))
            fg.append(sn-sb)
        gains[seed]=fg
    return gains
rng=np.random.RandomState(11); log=[]
t0=time.time()
# 冷启动: 直接部署一批"时间核/混合"候选
for rnd in range(1,3):
    cands=[]
    for _ in range(14):
        d=dict(family='time_kernel',budget=1)
        d.update(kernel=rng.choice(['rbf','lap','rq'],p=[.5,.3,.2]),gamma=float(np.exp(rng.uniform(np.log(.5),np.log(2.5)))),
                 alpha=float(np.exp(rng.uniform(np.log(.005),np.log(.12)))),pair_weight=float(rng.choice([0.,.15,.25,.35])),
                 blend_w=float(rng.uniform(.55,1.0)))
        cands.append(d)
    print('--- 第%d轮: 真评估 %d 个候选 (累计 %.0fs) ---'%(rnd,len(cands),time.time()-t0),flush=True)
    for d in cands:
        g=deploy(d)
        sel=DR.select_robust(g[0],g[99],exposure=rnd)
        log.append(dict(proposal=d,gains={'p':g[0],'c':g[99]},selector=sel))
        if sel['promoted']:
            print('   ✅ 晋升 mean %.4f/%.4f min %.4f/%.4f robust %+.4f | %s'%(sel['mean_proposal'],sel['mean_critic'],sel['min_proposal'],sel['min_critic'],sel['robust_score'],json.dumps({k:v for k,v in d.items() if k!='family'})),flush=True)
        else:
            print('   ❌ mean %+.4f/%+.4f | %s'%(sel['mean_proposal'],sel['mean_critic'],json.dumps({k:v for k,v in d.items() if k!='family'})[:80]),flush=True)
best=max(log,key=lambda r:r['selector']['robust_score']) if log else None
print(); print('=== 修正版 RRSI 结果 ===')
prom=[r for r in log if r['selector']['promoted']]
print('  真评估 %d 个, 晋升 %d 个'%(len(log),len(prom)))
for r in sorted(prom,key=lambda z:-z['selector']['robust_score'])[:5]:
    s=r['selector']; print('   robust %+.4f mean %.4f/%.4f  %s'%(s['robust_score'],s['mean_proposal'],s['mean_critic'],json.dumps({k:v for k,v in r['proposal'].items() if k!='family'})))
json.dump(log,open(W+r'\rrsi\log_fixed.json','w'),ensure_ascii=False,indent=1)
print('DONE',flush=True)

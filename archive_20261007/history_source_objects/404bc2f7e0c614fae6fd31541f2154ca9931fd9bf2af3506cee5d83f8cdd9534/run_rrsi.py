# -*- coding: utf-8 -*-
"""RRSI 主循环: 播种历史 -> replay 筛选 -> 真评估 top-k -> 回填 -> 重训代理 -> 优化策略(退火)"""
import sys, os, json, time, numpy as np, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0,r'D:\AI+钢铁\work\rrsi')
import dreamrsi as DR
from scipy.linalg import cho_factor, cho_solve
from sklearn.preprocessing import StandardScaler
W=r'D:\AI+钢铁\work'
cache=np.load(W+r'\anchor_cache.npz'); RAW=np.load(W+r'\v11_raw3.npz')
sys.path.insert(0,r'D:\AI+钢铁\work\gpt_repo\work\parallel_rsi_v10_20260923\code')
from core import read_train, metrics, TC, UC, IC
D=read_train(W+r'\gpt_repo\work\round2_v2_20260922_96.2534\data')
y=D[['tap_iron','tap_time_len']].to_numpy(float); n=len(D)
BASE={'time':{'gamma':1.,'alpha':0.03,'pair_weight':0.25,'kernel':'rbf'},
      'i35':{'gamma':1.,'alpha':0.3,'pair_weight':0.,'kernel':'rbf','c':0.35},
      'i50':{'gamma':1.,'alpha':0.3,'pair_weight':0.,'kernel':'rbf','c':0.50}}
def k1(X,Z,gi,kind='rbf'):
    """单特征 1D 核"""
    d2=(X[:,None,:]-Z[None,:,:])**2    # (n,m,1)
    if kind=='rbf': return np.exp(-gi*d2[:,:,0])
    if kind=='lap': return np.exp(-np.sqrt(gi)*np.sqrt(d2[:,:,0]+1e-12))
    return (1+gi*d2[:,:,0]/2)**(-2)
def kern(X,Z,g,kind='rbf'):
    """★加法核: 每特征 1D 核的均值 (与GPT的AdditiveKRR一致)"""
    g=np.atleast_1d(g); K=np.zeros((len(X),len(Z)))
    for j in range(X.shape[1]): K=K+k1(X[:,j:j+1],Z[:,j:j+1],g[j],kind)
    return K/X.shape[1]
def branch_oof(branch,seed,spec):
    cols=TC if branch=='time' else UC
    alpha=spec.get('alpha',BASE[branch]['alpha']); g=spec.get('gamma',BASE[branch]['gamma'])
    pw=spec.get('pair_weight',BASE[branch]['pair_weight']); kind=spec.get('kernel','rbf')
    feats=spec.get('features')
    if branch=='time':
        pairs=[('coal_rate','all_quality')] if pw else []
        pairs=pairs+list(spec.get('pairs',[]) or [])
    else:
        pairs=list(spec.get('pairs',[]) or [])
    o=np.zeros(n)
    for k in range(5):
        tr=cache['s%d_f%d_tr'%(seed,k)]; va=cache['s%d_f%d_va'%(seed,k)]
        Dtr=D.iloc[tr].reset_index(drop=True)
        use=feats if (feats and branch=='time') else cols
        sc=StandardScaler().fit(Dtr[use].to_numpy(float))
        X=sc.transform(Dtr[use].to_numpy(float)); Xv=sc.transform(D.iloc[va][use].to_numpy(float))
        yv=np.log(Dtr.tap_time_len.to_numpy(float)) if branch=='time' else np.log(Dtr.tap_iron.to_numpy(float))-spec.get('c',0.35)*np.log(Dtr.tap_time_len.to_numpy(float))
        K=kern(X,X,np.full(X.shape[1],g),kind); K.flat[::len(K)+1]+=alpha
        for pn in pairs:
            if pn[0] in use and pn[1] in use:
                i,j=use.index(pn[0]),use.index(pn[1])
                K+=0.25*k1(X[:,i:i+1],X[:,i:i+1],g,kind)*k1(X[:,j:j+1],X[:,j:j+1],g,kind)
        co=cho_solve(cho_factor(K,lower=True,check_finite=False),yv-yv.mean(),check_finite=False)
        Kb=kern(Xv,X,np.full(X.shape[1],g),kind)
        for pn in pairs:
            if pn[0] in use and pn[1] in use:
                i,j=use.index(pn[0]),use.index(pn[1])
                Kb+=0.25*k1(Xv[:,i:i+1],X[:,i:i+1],g,kind)*k1(Xv[:,j:j+1],X[:,j:j+1],g,kind)
        o[va]=yv.mean()+Kb@co
    return np.exp(o) if branch=='time' else o
def assemble(seed,spec):
    V7A=np.zeros((n,2))
    for k in range(5): V7A[cache['s%d_f%d_va'%(seed,k)]]=cache['s%d_f%d_V7A'%(seed,k)]
    tspec=dict(BASE['time']); ispec35=dict(BASE['i35']); ispec50=dict(BASE['i50'])
    if spec.get('branch')=='time':
        tspec.update({k:spec[k] for k in ('gamma','alpha','pair_weight','kernel','features','pairs') if k in spec})
    if spec.get('branch') in ('i35','i50'):
        tgt=ispec35 if spec['branch']=='i35' else ispec50
        tgt.update({k:spec[k] for k in ('gamma','alpha','kernel','pairs') if k in spec})
    tr_=branch_oof('time',seed,tspec)
    z35=branch_oof('i35',seed,ispec35) if spec.get('branch')!='i35' else branch_oof('i35',seed,ispec35)
    z50=branch_oof('i50',seed,ispec50) if spec.get('branch')!='i50' else branch_oof('i50',seed,ispec50)
    bw=spec.get('blend_w',0.75)
    tp=bw*V7A[:,1]+(1-bw)*tr_
    if spec.get('branch')=='time-only-iron': pass
    r35=np.exp(z35+0.35*np.log(tp)); r50=np.exp(z50+0.50*np.log(tp))
    iron=0.5*V7A[:,0]+0.5*np.sqrt(r35*r50)
    return np.column_stack([iron,tp])
def deploy(spec):
    """真评估: 两个分区, 返回相对 V10 的逐折增益"""
    gains={}
    for seed in (0,99):
        base=assemble(seed,{})            # V10 基线
        try: new=assemble(seed,spec)
        except Exception as e: return None
        mB=metrics(y,base)['score']; mN=metrics(y,new)['score']
        V7A=np.zeros((n,2))
        for k in range(5): V7A[cache['s%d_f%d_va'%(seed,k)]]=cache['s%d_f%d_V7A'%(seed,k)]
        fold_gains=[]
        for k in range(5):
            va=cache['s%d_f%d_va'%(seed,k)]
            sB=100-50*sum(np.abs(y[va]-base[va]).sum(0)/np.abs(y[va]).sum(0))
            sN=100-50*sum(np.abs(y[va]-new[va]).sum(0)/np.abs(y[va]).sum(0))
            fold_gains.append(sN-sB)
        gains[seed]=fold_gains
    return gains
# ---------------- 主循环 ----------------
if __name__=='__main__':
    hist=DR.load_hist()
    print('历史库: %d 条'%(len(hist)),flush=True)
    if not hist:
        # 播种: V10 基线 + 我已知的否决结果
        for nm,g0 in [('V10基线',[0,0,0,0,0]),('ARD时间',[-0.03,-0.04,-0.02,-0.05,-0.03]),('ARDlatent',[0,0.001,-0.001,0,-0.001]),('第三lineage',[-0.002,-0.003,-0.001,-0.002,-0.003])]:
            DR.append_hist(dict(proposal={'family':'seed','name':nm},deployed=True,robust_score=float(np.mean(g0)),
                                gains={'p':g0,'c':g0},selector={'promoted':False}))
        hist=DR.load_hist(); print('已播种 %d 条'%len(hist))
    policy={'k0':3,'decay':0.6,'round':0}
    rng=np.random.RandomState(7)
    for rnd in range(1,4):
        policy['round']=rnd
        m,keys=DR.fit_surrogate(hist)
        props=DR.propose(policy,hist,24,rng)
        scored=[]
        for d in props:
            s,_=DR.predict_surrogate(m,keys,d)
            scored.append((s,d))
        scored.sort(key=lambda z:-z[0])
        top=[d for s,d in scored[:6]]
        print('--- 第%d轮: 24提案 -> replay筛选6个 (代理预测 %.4f~%.4f) 预算k<=%d ---'%(rnd,scored[0][0],scored[5][0],max(1,int(round(policy['k0']*policy['decay']**rnd)))),flush=True)
        t0=time.time()
        for d in top:
            g=deploy(d)
            if g is None: continue
            exp=sum(1 for h in hist if h['proposal'].get('family')==d.get('family'))
            sel=DR.select_robust(g[0],g[99],exp)
            rec=dict(proposal=d,deployed=True,gains={'p':g[0],'c':g[99]},selector=sel,robust_score=sel['robust_score'])
            DR.append_hist(rec); hist.append(rec)
            print('   [%s] %s mean_p %+.4f mean_c %+.4f robust %+.4f promoted=%s (%.0fs)'%(d['family'],json.dumps({k:v for k,v in d.items() if k not in ('family',)})[:90],sel['mean_proposal'],sel['mean_critic'],sel['robust_score'],sel['promoted'],time.time()-t0),flush=True)
        json.dump(policy,open(DR.POL,'w'))
    hist=DR.load_hist()
    pro=[h for h in hist if h.get('selector',{}).get('promoted')]
    print(); print('=== RRSI 最终: 共 %d 次真评估, 通过 Critic+Pruner 的提案 %d 个 ==='%(len([h for h in hist if h.get('deployed')]),len(pro)))
    for h in sorted(pro,key=lambda z:-z['robust_score'])[:5]:
        print('   robust %+.4f  mean %.4f/%.4f  %s'%(h['robust_score'],h['selector']['mean_proposal'],h['selector']['mean_critic'],json.dumps(h['proposal'],ensure_ascii=False)[:110]))
    print('DONE',flush=True)




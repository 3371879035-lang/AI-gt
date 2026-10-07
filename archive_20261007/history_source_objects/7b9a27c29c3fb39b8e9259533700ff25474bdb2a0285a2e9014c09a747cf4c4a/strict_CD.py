# -*- coding: utf-8 -*-
"""严格版 C+D: (C) 完整pipeline(含模型选择)的标签置换零分布  (D) 多类信号注入的功效分析
   统计量统一为 dScore = 100*0.5*[(WMAPE_null - WMAPE_model)_iron + (WMAPE_null - WMAPE_model)_time]
   WMAPE_null = 折内中位数基线;  dScore>0 表示模型优于常数基线"""
import numpy as np, pandas as pd, json, time, sys
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.neighbors import KNeighborsRegressor
from scipy.stats import norm
import lightgbm as lgb, warnings
warnings.filterwarnings('ignore')
R=r'D:\AI+钢铁\复赛数据'
d=pd.read_csv(R+r'\复赛_train\train_samples.csv').merge(pd.read_csv(R+r'\复赛_train\train_features.csv'),on='sample_id')
C=[c for c in d.columns if c not in ('sample_id','tap_iron','tap_time_len')]
X=d[C].values.astype(float)
# 标准化特征(供信号注入与线性模型使用)
mu,sd=X.mean(0),X.std(0); Xs=(X-mu)/sd
YI=d.tap_iron.values.astype(float); YT=d.tap_time_len.values.astype(float)
n=len(X); NF=4
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
def pipeline_dscore(Xin,yI,yT,seed=0,candidates=('ridge','lgbm','lgbm_deep','knn')):
    """返回每个候选模型的 dScore, 以及 best-of 的 dScore"""
    kf=list(KFold(NF,shuffle=True,random_state=seed).split(Xin))
    preds={c:{'I':np.zeros(n),'T':np.zeros(n)} for c in candidates}
    nullI=np.zeros(n); nullT=np.zeros(n)
    for tr,va in kf:
        nullI[va]=np.median(yI[tr]); nullT[va]=np.median(yT[tr])
        for c in candidates:
            if c=='ridge': m=make_pipeline(StandardScaler(),RidgeCV(alphas=np.logspace(-2,3,10)))
            elif c=='lgbm': m=lgb.LGBMRegressor(objective='mae',n_estimators=150,learning_rate=0.06,num_leaves=15,n_jobs=2,min_child_samples=30,subsample=0.8,colsample_bytree=0.7,verbose=-1,random_state=0)
            elif c=='lgbm_deep': m=lgb.LGBMRegressor(objective='mae',n_estimators=200,learning_rate=0.06,num_leaves=63,n_jobs=2,min_child_samples=5,subsample=0.9,colsample_bytree=0.9,verbose=-1,random_state=0)
            elif c=='knn': m=make_pipeline(StandardScaler(),KNeighborsRegressor(n_neighbors=50))
            m.fit(Xin[tr],yI[tr]); preds[c]['I'][va]=m.predict(Xin[va])
            m.fit(Xin[tr],yT[tr]); preds[c]['T'][va]=m.predict(Xin[va])
    out={}
    for c in candidates:
        out[c]=100*0.5*((wm(yI,nullI)-wm(yI,preds[c]['I']))+(wm(yT,nullT)-wm(yT,preds[c]['T'])))
    out['best']=max(out.values())
    out['nullI']=nullI; out['nullT']=nullT; out['preds']=preds
    return out
def fixed_dscore(Xin,yI,yT,seed=0):
    return pipeline_dscore(Xin,yI,yT,seed,candidates=('lgbm',))['lgbm']

# ---------------- C: 置换零分布 ----------------
NPERM=int(sys.argv[1]) if len(sys.argv)>1 else 200
rng=np.random.RandomState(2024); t0=time.time()
null_fixed=[]; null_best=[]
obs=pipeline_dscore(X,Xs*0+YI,0*YT+YT,0) if False else None
obs=pipeline_dscore(X,YI,YT,0)
print('[C] 真实标签下的 dScore: '+', '.join('%s=%+.4f'%(k,v) for k,v in obs.items() if isinstance(v,float)),flush=True)
for i in range(NPERM):
    perm=rng.permutation(n)
    r=pipeline_dscore(X,YI[perm],YT[perm],seed=0)
    null_fixed.append(r['lgbm']); null_best.append(r['best'])
    if (i+1)%20==0:
        print('[C] %d/%d  permutations  %.1f min  null_fixed=%.4f+-%.4f  null_best=%.4f+-%.4f'%(
            i+1,NPERM,(time.time()-t0)/60,np.mean(null_fixed),np.std(null_fixed),np.mean(null_best),np.std(null_best)),flush=True)
tau95=float(np.percentile(null_fixed,95)); tau99=float(np.percentile(null_fixed,99))
tau95b=float(np.percentile(null_best,95))
pval=float((1+np.sum(np.array(null_fixed)>=obs['lgbm']))/(1+len(null_fixed)))
resC=dict(NPERM=NPERM,obs=float(obs['lgbm']),obs_best=float(obs['best']),
          null_fixed_mean=float(np.mean(null_fixed)),null_fixed_sd=float(np.std(null_fixed)),
          tau95=tau95,tau99=tau99,tau95_best=tau95b,p_value=pval,
          null_fixed=null_fixed,null_best=null_best)
json.dump(resC,open(r'D:\AI+钢铁\work\strict_C.json','w'),ensure_ascii=False,indent=1)
print('[C] 完成: p=%.4f tau95=%.4f  用时 %.1f min'%(pval,tau95,(time.time()-t0)/60),flush=True)

# ---------------- D: 信号注入功效 ----------------
def make_signal(kind,rng):
    if kind=='linear':
        a=rng.normal(size=Xs.shape[1]); s=Xs@a
    elif kind=='monotone':
        a=rng.normal(size=Xs.shape[1]); s=np.tanh(Xs@a)
    elif kind=='interaction':
        i,j=rng.choice(Xs.shape[1],2,replace=False); s=Xs[:,i]*Xs[:,j]
    elif kind=='xor':
        i,j=rng.choice(Xs.shape[1],2,replace=False); s=np.sign(Xs[:,i])*np.sign(Xs[:,j])
    elif kind=='sparse_cubic':
        idx=rng.choice(Xs.shape[1],3,replace=False); s=Xs[:,idx[0]]*Xs[:,idx[1]]*Xs[:,idx[2]]
    elif kind=='subgroup':
        idx=rng.choice(Xs.shape[1],2,replace=False); i,j=idx
        s=((np.abs(Xs[:,i])<0.7)&(np.abs(Xs[:,j])<0.7)).astype(float)
    elif kind=='threshold':
        i=rng.integers(Xs.shape[1]); s=(Xs[:,i]>np.quantile(Xs[:,i],0.75)).astype(float)
    elif kind=='smooth':
        i,j=rng.choice(Xs.shape[1],2,replace=False); s=np.sin(1.5*Xs[:,i])+0.5*Xs[:,j]**2
    s=(s-s.mean())/(s.std()+1e-12); return s
def gen_labels(s,rho,ybase,rng):
    u=norm.cdf(rho*s+np.sqrt(max(0,1-rho**2))*rng.normal(size=n))
    ys=np.sort(ybase)
    return ys[np.clip((u*n).astype(int),0,n-1)], ys[np.clip((norm.cdf(rho*s)*n).astype(int),0,n-1)]
def oracle_dscore(s,rho,ybase,rng):
    y,po=gen_labels(s,rho,ybase,rng); c=np.median(y)
    return 100*0.5*((wm(y,np.full(n,c))-wm(y,po)))
def calibrate(s,target,rng):
    lo,hi=0.0,0.995
    for _ in range(40):
        mid=(lo+hi)/2
        if oracle_dscore(s,mid,YI,rng)+oracle_dscore(s,mid,YT,rng)<target: lo=mid
        else: hi=mid
    return (lo+hi)/2
kinds=['linear','monotone','interaction','xor','sparse_cubic','subgroup','threshold','smooth']
targets=[0.5,1.0,2.0]; NREP=int(sys.argv[2]) if len(sys.argv)>2 else 40
power={}; det=[]
for kind in kinds:
    s=make_signal(kind,rng)
    for tg in targets:
        rho=calibrate(s,tg,rng); hits=0; obslist=[]
        for rep in range(NREP):
            r2=np.random.RandomState(1000+rep)
            yI,_=gen_labels(s,rho,YI,r2); yT,_=gen_labels(s,rho,YT,r2)
            v=fixed_dscore(X,yI,yT,seed=0); obslist.append(v); hits+= (v>tau95)
        power['%s_%.1f'%(kind,tg)]=dict(rho=float(rho),hits=int(hits),n=NREP,power=hits/NREP,
                                       mean_dscore=float(np.mean(obslist)),sd=float(np.std(obslist)))
        print('[D] %-13s target=%.1f  rho=%.3f  power=%.2f  mean_dScore=%+.4f'%(kind,tg,rho,hits/NREP,np.mean(obslist)),flush=True)
resD=dict(tau95=tau95,kinds=kinds,targets=targets,NREP=NREP,power=power)
json.dump(resD,open(r'D:\AI+钢铁\work\strict_D.json','w'),ensure_ascii=False,indent=1)
print('[D] 完成  总用时 %.1f min'%((time.time()-t0)/60),flush=True)


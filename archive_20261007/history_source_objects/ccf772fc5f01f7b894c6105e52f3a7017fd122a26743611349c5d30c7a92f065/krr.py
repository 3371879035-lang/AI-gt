"""NEW FUNCTION CLASS: kernel methods. KRR with ARD-RBF / Matern-5/2 kernels,
hyperparameters (length scales + noise + alpha) optimised by LOO-CV. LOO by dev fold."""
import os,sys,json,csv,time
import numpy as np
from pathlib import Path
D=Path('/root/autodl-tmp/kit/data')
def feats(p,sp=None):
    with p.open(encoding='utf-8-sig',newline='') as fh:
        r=csv.reader(fh); hdr=next(r); rows=[x for x in r if x]
    A=np.array([[float(v) for v in x[1:]] for x in rows])
    if sp is not None:
        with sp.open(encoding='utf-8-sig',newline='') as fh:
            rr=csv.DictReader(fh); A=np.hstack([A,np.array([[float(x['spout_no'])] for x in rr])])
    return A
X=feats(D/'train_features.csv',D/'train_samples.csv')
with (D/'train_samples.csv').open(encoding='utf-8-sig',newline='') as fh:
    Y=np.array([[float(r['tap_iron']),float(r['tap_time_len'])] for r in csv.DictReader(fh)])
z=np.load(str(D/'yardstick.npz')); folds={k:z[k] for k in z.files}
MU=X.mean(0); SD=X.std(0)+1e-9
def wm(p,y): return float(np.abs(p-y).sum()/np.abs(y).sum())
def rbf(A,B,ls):
    Aa=A/ls; Bb=B/ls
    d2=((Aa[:,None,:]-Bb[None,:,:])**2).sum(-1)
    return np.exp(-0.5*d2)
def matern52(A,B,ls):
    Aa=A/ls; Bb=B/ls
    d=np.sqrt(((Aa[:,None,:]-Bb[None,:,:])**2).sum(-1)+1e-12)
    s=np.sqrt(5)*d
    return (1+s+s*s/3.0)*np.exp(-s)
def krr_fit_predict(Ktr,ytr,Kva,alpha):
    n=len(Ktr); A=Ktr+alpha*np.eye(n)
    c=np.linalg.solve(A,ytr)
    return Kva@c
def loo_score(K,y,alpha):
    n=len(K); A=K+alpha*np.eye(n)
    Ai=np.linalg.inv(A)
    c=Ai@y
    # LOO residuals: y_i - c_i / Ai_ii
    r=(y-c/np.diag(Ai))
    return float(np.abs(r).mean()), r
def optimise(Xtr,ytr,seed=0,iters=60):
    n,d=Xtr.shape
    ls=np.ones(d)*1.0
    alpha=1.0
    best=(9e9,ls.copy(),alpha,None)
    rng=np.random.default_rng(seed)
    for it in range(iters):
        # coordinate descent over length scales (log space) + alpha
        improved=False
        for j in range(d):
            for delta in (0.5,1.0,2.0,-0.5,-1.0,-2.0):
                ls2=ls.copy(); ls2[j]=np.clip(ls[j]*np.exp(delta*0.5),0.05,20)
                K=rbf(Xtr,Xtr,ls2)
                s,_=loo_score(K,ytr,alpha)
                if s<best[0]: best=(s,ls2.copy(),alpha,None); ls=ls2; improved=True
        for a in (0.03,0.1,0.3,1.0,3.0):
            K=rbf(Xtr,Xtr,ls); s,_=loo_score(K,ytr,a)
            if s<best[0]: best=(s,ls.copy(),a,None); alpha=a; improved=True
        if not improved and it>5: break
    return best[1],best[2],best[0]
res={}
for f in range(3):
    va=folds['dev%d_idx'%f]; Yva=folds['dev%d_y'%f]; BASE=folds['dev%d_base'%f]
    tr=np.concatenate([folds['dev%d_idx'%g] for g in range(3) if g!=f])
    Xtr=(X[tr]-MU)/SD; Xva=(X[va]-MU)/SD
    line=[]
    for ti,tname in ((0,'iron'),(1,'time')):
        y=Y[tr,ti]
        t0=time.time()
        ls,alpha,loo=optimise(Xtr,y,seed=f)
        Ktr=rbf(Xtr,Xtr,ls); Kva=rbf(Xva,Xtr,ls)
        pr=krr_fit_predict(Ktr,y,Kva,alpha)
        base=BASE[:,ti]; yv=Yva[:,ti]; c=pr-(pr.mean()-base.mean())
        gain=max(wm(base,yv)-wm((1-w)*base+w*c,yv) for w in (0.05,0.1,0.2,0.3,0.5,0.8))
        res.setdefault(tname,[]).append(gain)
        line.append("%s MAE %.3f (inc %.3f) looMAE %.3f alpha %.2f gain %+.5f [%.0fs]"%(
            tname,np.abs(pr-yv).mean(),np.abs(base-yv).mean(),loo,alpha,gain,time.time()-t0))
    print("KRR fold%d | %s"%(f," | ".join(line)),flush=True)
print("SUMMARY %s"%{k:(round(float(np.mean(v)),5),round(float(np.min(v)),5)) for k,v in res.items()},flush=True)
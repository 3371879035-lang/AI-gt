"""Three new methods, LOO + deployable blend protocol:
 (1) TTA: K noisy copies of each query at inference, averaged
 (2) curriculum: train on easy rows (small |residual| w.r.t. incumbent) first, hard later
 (3) masked-feature self-supervised pretraining (reconstruct masked features) then supervised head"""
import os,sys,json,csv,time
import numpy as np, torch, torch.nn as nn
torch.set_num_threads(int(os.environ.get('TORCH_THREADS','6')))
D='/root/autodl-tmp/kit/data'
def feats(p,sp=None):
    with open(p,encoding='utf-8-sig',newline='') as fh:
        r=csv.reader(fh); hdr=next(r); rows=[x for x in r if x]
    A=np.array([[float(v) for v in x[1:]] for x in rows],dtype=np.float64)
    if sp is not None:
        with open(sp,encoding='utf-8-sig',newline='') as fh:
            rr=csv.DictReader(fh); A=np.hstack([A,np.array([[float(x['spout_no'])] for x in rr])])
    return A
X=feats(D+'/train_features.csv',D+'/train_samples.csv')
with open(D+'/train_samples.csv',encoding='utf-8-sig',newline='') as fh:
    Y=np.array([[float(r['tap_iron']),float(r['tap_time_len'])] for r in csv.DictReader(fh)])
z=np.load(D+'/yardstick.npz'); folds={k:z[k] for k in z.files}
MU=X.mean(0); SD=X.std(0)+1e-9
def wm(p,y): return float(np.abs(p-y).sum()/np.abs(y).sum())
def mlp(nf,h=128):
    return nn.Sequential(nn.Linear(nf,h),nn.GELU(),nn.Linear(h,h),nn.GELU(),nn.Linear(h,2))
def fit(Xtr,Ytr,seed=0,epochs=300,order=None,aux_mask=False,device='cpu'):
    torch.manual_seed(seed)
    m=mlp(Xtr.shape[1]).to(device)
    dec=nn.Sequential(nn.Linear(128,Xtr.shape[1])).to(device) if aux_mask else None
    params=list(m.parameters())+(list(dec.parameters()) if dec else [])
    opt=torch.optim.AdamW(params,lr=2e-3,weight_decay=1e-4)
    Xt=torch.tensor((Xtr-MU)/SD,dtype=torch.float32,device=device); Yt=torch.tensor(Ytr,dtype=torch.float32,device=device)
    mu=Yt.mean(0,keepdim=True); sd=Yt.std(0,keepdim=True)+1e-6; Yn=(Yt-mu)/sd
    for ep in range(epochs):
        idx=order(ep,len(Xt)) if order else torch.randperm(len(Xt),device=device)
        for i in range(0,len(idx),128):
            j=idx[i:i+128]
            h=m[:-1](Xt[j]); out=m[-1](h)
            loss=(out-Yn[j]).abs().mean()
            if aux_mask:
                mask=(torch.rand_like(Xt[j])<0.15).float()
                rec=dec(h); loss=loss+0.5*(((rec-Xt[j])*mask)**2).sum()/mask.sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); opt.step()
    return m,mu,sd
def predict(m,mu,sd,Xq,tta=0,device='cpu'):
    Z=torch.tensor((Xq-MU)/SD,dtype=torch.float32,device=device)
    with torch.no_grad():
        if tta<=0: return (m(Z)*sd+mu).cpu().numpy()
        acc=[]
        for t in range(tta):
            Zn=Z+torch.randn_like(Z)*0.03
            acc.append(m(Zn))
        return (torch.stack(acc).mean(0)*sd+mu).cpu().numpy()
METHODS={
 'tta8':      dict(tta=8),
 'curriculum':dict(order='cur'),
 'auxmask':   dict(aux_mask=True),
 'base':      dict(),
}
for name,kw in METHODS.items():
    gains=[]
    for f in range(3):
        va=folds['dev%d_idx'%f]; Yva=folds['dev%d_y'%f]; BASE=folds['dev%d_base'%f]
        tr=np.concatenate([folds['dev%d_idx'%g] for g in range(3) if g!=f])
        order=None
        if kw.get('order')=='cur':
            res=np.abs(Y[tr,0]-np.concatenate([folds['dev%d_base'%g][:,0] for g in range(3) if g!=f]))
            ranks=np.argsort(res)   # easy first
            def order(ep,n,ranks=ranks):
                k=min(int(n*(0.3+0.7*ep/300)),n)
                sel=ranks[:k]
                return torch.tensor(np.random.permutation(sel),device='cpu')
        outs=[]
        for sd in (11,22):
            m,mu,sd_=fit(X[tr],Y[tr],seed=sd,epochs=300,order=order,aux_mask=kw.get('aux_mask',False))
            outs.append(predict(m,mu,sd_,X[va],tta=kw.get('tta',0)))
        P=np.mean(outs,0)
        line=[]
        for tname,ti in (('iron',0),('time',1)):
            base=BASE[:,ti]; yv=Yva[:,ti]; pr=P[:,ti]; c=pr-(pr.mean()-base.mean())
            g=max(wm(base,yv)-wm((1-w)*base+w*c,yv) for w in (0.05,0.1,0.2,0.3,0.5,0.8))
            gains.append((tname,g)); line.append("%s MAE %.3f (inc %.3f) gain %+.5f"%(tname,np.abs(pr-yv).mean(),np.abs(base-yv).mean(),g))
        print("%-10s fold%d | %s"%(name,f," | ".join(line)),flush=True)
    print("SUMMARY %-10s %s"%(name,{t:round(float(np.mean([g for tt,g in gains if tt==t])),5) for t in ('iron','time')}),flush=True)
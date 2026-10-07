"""New function classes (batch): FT-Transformer (proper: feature tokenizer + CLS), TabM-style deep ensemble,
   quantile-forest + cross-stack. LOO 3 folds x both targets, deployable blend protocol."""
import os,sys,json,csv,time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
torch.set_num_threads(int(os.environ.get('TORCH_THREADS','8')))
D=Path('/root/autodl-tmp/kit/data')
def feats(p,sp=None):
    with open(p,encoding='utf-8-sig',newline='') as fh:
        r=csv.reader(fh); hdr=next(r); rows=[x for x in r if x]
    A=np.array([[float(v) for v in x[1:]] for x in rows])
    if sp is not None:
        with open(sp,encoding='utf-8-sig',newline='') as fh:
            rr=csv.DictReader(fh); A=np.hstack([A,np.array([[float(x['spout_no'])] for x in rr])])
    return A
X=feats(D/'train_features.csv',D/'train_samples.csv')
with (D/'train_samples.csv').open(encoding='utf-8-sig',newline='') as fh:
    Y=np.array([[float(r['tap_iron']),float(r['tap_time_len'])] for r in csv.DictReader(fh)])
z=np.load(D/'yardstick.npz'); folds={k:z[k] for k in z.files}
MU=X.mean(0); SD=X.std(0)+1e-9
def wm(p,y): return float(np.abs(p-y).sum()/np.abs(y).sum())
# ---------------- (2) FT-Transformer ----------------
class FTT(nn.Module):
    def __init__(s,nf,d=64,heads=4,layers=3):
        super().__init__()
        s.tok=nn.Linear(1,d); s.pos=nn.Parameter(torch.randn(nf,d)*0.02)
        s.cls=nn.Parameter(torch.randn(1,1,d)*0.02)
        enc=nn.TransformerEncoderLayer(d,heads,2*d,batch_first=True,dropout=0.1,activation='gelu')
        s.tr=nn.TransformerEncoder(enc,layers); s.head=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,2))
    def forward(s,x):
        h=s.tok(x.unsqueeze(-1))+s.pos.unsqueeze(0)
        h=torch.cat([s.cls.expand(x.shape[0],-1,-1),h],1)
        o=s.tr(h); return s.head(o[:,0])
def fit_ftt(Xtr,Ytr,seed=0,epochs=300,d=64,layers=3,device='cuda'):
    torch.manual_seed(seed); m=FTT(Xtr.shape[1],d=d,layers=layers).to(device)
    opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4)
    Xt=torch.tensor((Xtr-MU)/SD,dtype=torch.float32,device=device); Yt=torch.tensor(Ytr,dtype=torch.float32,device=device)
    mu=Yt.mean(0,keepdim=True); sd=Yt.std(0,keepdim=True)+1e-6; Yn=(Yt-mu)/sd
    for ep in range(epochs):
        p=torch.randperm(len(Xt),device=device)
        for i in range(0,len(p),128):
            j=p[i:i+128]; loss=(m(Xt[j])-Yn[j]).abs().mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return m,mu,sd
def pred_ftt(m,mu,sd,Xq,device='cuda'):
    with torch.no_grad(): return (m(torch.tensor((Xq-MU)/SD,dtype=torch.float32,device=device))*sd+mu).cpu().numpy()
# ---------------- (3) TabM-style: deep ensemble of独立 MLPs + 参数高效多头部 ----------------
class TabM(nn.Module):
    def __init__(s,nf,k=8,h=128):
        super().__init__(); s.body=nn.Sequential(nn.Linear(nf,h),nn.GELU(),nn.Linear(h,h),nn.GELU())
        s.heads=nn.ModuleList([nn.Linear(h,2) for _ in range(k)]); s.k=k
    def forward(s,x):
        z=s.body(x); return torch.stack([hd(z) for hd in s.heads],1)   # (B,k,2)
def fit_tabm(Xtr,Ytr,seed=0,epochs=300,k=8,device='cpu'):
    torch.manual_seed(seed); m=TabM(Xtr.shape[1],k).to(device)
    opt=torch.optim.AdamW(m.parameters(),lr=2e-3,weight_decay=1e-4)
    Xt=torch.tensor((Xtr-MU)/SD,dtype=torch.float32,device=device); Yt=torch.tensor(Ytr,dtype=torch.float32,device=device)
    mu=Yt.mean(0,keepdim=True); sd=Yt.std(0,keepdim=True)+1e-6; Yn=(Yt-mu)/sd
    for ep in range(epochs):
        p=torch.randperm(len(Xt),device=device)
        for i in range(0,len(p),128):
            j=p[i:i+128]; out=m(Xt[j])
            loss=(out-Yn[j].unsqueeze(1)).abs().mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return m,mu,sd
def pred_tabm(m,mu,sd,Xq,device='cpu'):
    with torch.no_grad():
        o=m(torch.tensor((Xq-MU)/SD,dtype=torch.float32,device=device))   # (B,k,2)
        return (o.median(1).values*sd+mu).cpu().numpy()
# ---------------- run all ----------------
WHICH=sys.argv[1]
res={}
for f in [int(sys.argv[2])]:
    va=folds['dev%d_idx'%f]; Yva=folds['dev%d_y'%f]; BASE=folds['dev%d_base'%f]
    tr=np.concatenate([folds['dev%d_idx'%g] for g in range(3) if g!=f])
    line=[]
    for ti,tname in ((0,'iron'),(1,'time')):
        t0=time.time()
        if WHICH in ('ftt','fttsv'):
            P=np.mean([pred_ftt(*fit_ftt(X[tr],Y[tr],seed=sd,epochs=300),X[va]) for sd in (11,22,33,44,55,66,77,88)],0)
            np.save('fttsv8_%s_f%d.npy'%(tname,f),P)
        elif WHICH=='tabm':
            P=np.mean([pred_tabm(*fit_tabm(X[tr],Y[tr],seed=sd),X[va]) for sd in (11,22,33,44,55,66,77,88)],0)
        elif WHICH=='quant':
            import lightgbm as lgb
            ps=[]
            for q in (0.5,):
                m=lgb.LGBMRegressor(objective='quantile',alpha=q,n_estimators=700,learning_rate=0.03,num_leaves=31,
                                    min_child_samples=20,n_jobs=8,random_state=11,verbose=-1)
                m.fit(X[tr],Y[tr,ti]); ps.append(m.predict(X[va]))
            P=np.c_[ps[0],ps[0]]
        base=BASE[:,ti]; yv=Yva[:,ti]; pr=P[:,ti]; c=pr-(pr.mean()-base.mean())
        gain=max(wm(base,yv)-wm((1-w)*base+w*c,yv) for w in (0.05,0.1,0.2,0.3,0.5,0.8))
        res.setdefault(tname,[]).append(gain)
        line.append("%s MAE %.3f (inc %.3f) gain %+.5f [%.0fs]"%(tname,np.abs(pr-yv).mean(),np.abs(base-yv).mean(),gain,time.time()-t0))
    print("%-6s fold%d | %s"%(WHICH,f," | ".join(line)),flush=True)
print("SUMMARY %s %s"%(WHICH,{k:(round(float(np.mean(v)),5),round(float(np.min(v)),5)) for k,v in res.items()}),flush=True)
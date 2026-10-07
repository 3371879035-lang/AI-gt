"""REAL Transformer from scratch: 22 features as tokens (feature-token transformer), supervised, both targets."""
import os,sys,time,csv,json
import numpy as np, torch, torch.nn as nn
torch.set_num_threads(int(os.environ.get('TORCH_THREADS','8')))
D=Path=__import__('pathlib').Path('/root/autodl-tmp/kit/data')
def feats(p,sp=None):
    with open(p,encoding='utf-8-sig',newline='') as fh:
        r=csv.reader(fh); hdr=next(r); rows=[x for x in r if x]
    A=np.array([[float(v) for v in x[1:]] for x in rows],dtype=np.float64)
    if sp is not None:
        with open(sp,encoding='utf-8-sig',newline='') as fh:
            rr=csv.DictReader(fh); A=np.hstack([A,np.array([[float(x['spout_no'])] for x in rr])])
    return A
X=feats(D/'train_features.csv',D/'train_samples.csv')
with open(D/'train_samples.csv',encoding='utf-8-sig',newline='') as fh:
    Y=np.array([[float(r['tap_iron']),float(r['tap_time_len'])] for r in csv.DictReader(fh)])
z=np.load(str(D/'yardstick.npz')); folds={k:z[k] for k in z.files}
def wm(p,y): return float(np.abs(p-y).sum()/np.abs(y).sum())
MU=X.mean(0); SD=X.std(0)+1e-9
class FeatTok(nn.Module):
    """each feature -> token embedding via learned per-feature scalar encoder + value embedding"""
    def __init__(s,nf=22,d=96,layers=3,heads=4):
        super().__init__()
        s.w=nn.Parameter(torch.ones(nf)); s.b=nn.Parameter(torch.zeros(nf))
        s.val=nn.Linear(1,d); s.pos=nn.Parameter(torch.randn(nf,d)*0.02)
        s.cls=nn.Parameter(torch.randn(1,1,d)*0.02)
        enc=nn.TransformerEncoderLayer(d,heads,dim_feedforward=2*d,batch_first=True,dropout=0.05,activation='gelu')
        s.tr=nn.TransformerEncoder(enc,layers)
        s.head=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,2))
    def forward(s,x):
        v=(x*s.w+s.b).unsqueeze(-1)            # (B,F,1)
        h=s.val(v)+s.pos.unsqueeze(0)          # (B,F,d)
        c=s.cls.expand(x.shape[0],-1,-1)
        o=s.tr(torch.cat([c,h],1))
        return s.head(o[:,0])
def train(Xtr,Ytr,seed=0,epochs=300,device='cuda',lr=1e-3,d=96,layers=3):
    torch.manual_seed(seed)
    m=FeatTok(Xtr.shape[1],d,layers).to(device)
    opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=1e-4)
    Xt=torch.tensor((Xtr-MU)/SD,dtype=torch.float32,device=device); Yt=torch.tensor(Ytr,dtype=torch.float32,device=device)
    mu=Yt.mean(0,keepdim=True); sd=Yt.std(0,keepdim=True)+1e-6; Yn=(Yt-mu)/sd
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    for ep in range(epochs):
        perm=torch.randperm(len(Xt),device=device)
        for i in range(0,len(perm),128):
            j=perm[i:i+128]; loss=(m(Xt[j])-Yn[j]).abs().mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sch.step()
    return m,Xt,mu,sd
def pred(m,mu,sd,Xq,device='cuda'):
    with torch.no_grad():
        return (m(torch.tensor((Xq-MU)/SD,dtype=torch.float32,device=device))*sd+mu).cpu().numpy()
if __name__=='__main__':
    cfg=json.loads(sys.argv[1]) if len(sys.argv)>1 else {"d":96,"layers":3,"epochs":300}
    res={}
    for f in range(3):
        va=folds['dev%d_idx'%f]; Yva=folds['dev%d_y'%f]; BASE=folds['dev%d_base'%f]
        idxs=np.concatenate([folds['dev%d_idx'%g] for g in range(3) if g!=f])
        m,Xt,mu,sd=train(X[idxs],Y[idxs],seed=100+f,epochs=cfg['epochs'],d=cfg['d'],layers=cfg['layers'])
        P=pred(m,mu,sd,X[va])
        for tname,ti in (('iron',0),('time',1)):
            base=BASE[:,ti]; yv=Yva[:,ti]; pr=P[:,ti]
            c=pr-(pr.mean()-base.mean())
            g=max(wm(base,yv)-wm((1-w)*base+w*c,yv) for w in (0.05,0.1,0.2,0.3,0.5,0.8))
            res.setdefault(tname,[]).append(g)
            print("TRANSFORMER %s fold%d MAE %.3f (inc %.3f) gain %+.5f"%(tname,f,np.abs(pr-yv).mean(),np.abs(base-yv).mean(),g),flush=True)
    print("SUMMARY",{k:(round(float(np.mean(v)),5),round(float(np.min(v)),5)) for k,v in res.items()},flush=True)
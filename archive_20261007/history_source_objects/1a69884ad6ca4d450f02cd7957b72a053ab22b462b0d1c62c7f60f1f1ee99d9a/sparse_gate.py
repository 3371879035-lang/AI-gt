"""Sparse-gate + learned-interaction network (structure learned by the model itself):
   gate_i = sigmoid(theta_i)                     # which raw features matter (with L1 -> sparsity)
   pairwise products of gated features, low-rank bilinear coefficients (learned interactions)
   + MLP head. Trained from scratch, dual-objective (iron & time)."""
import os,sys,json,csv,time,math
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
    return A,hdr[1:]+(['spout_no'] if sp else [])
X,NAMES=feats(D+'/train_features.csv',D+'/train_samples.csv')
with open(D+'/train_samples.csv',encoding='utf-8-sig',newline='') as fh:
    Y=np.array([[float(r['tap_iron']),float(r['tap_time_len'])] for r in csv.DictReader(fh)])
z=np.load(D+'/yardstick.npz'); folds={k:z[k] for k in z.files}
MU=X.mean(0); SD=X.std(0)+1e-9
def wm(p,y): return float(np.abs(p-y).sum()/np.abs(y).sum())
class SparseGateNet(nn.Module):
    def __init__(s,nf,rank=6,hidden=128):
        super().__init__()
        s.theta=nn.Parameter(torch.randn(nf)*0.1)         # gate logits
        s.U=nn.Parameter(torch.randn(nf,rank)*0.1)        # low-rank interaction factors
        s.h=nn.Sequential(nn.Linear(nf+rank,hidden),nn.GELU(),nn.Linear(hidden,hidden),nn.GELU(),nn.Linear(hidden,2))
    def forward(s,x):
        g=torch.sigmoid(s.theta)
        z=x*g
        inter=torch.tanh((x.unsqueeze(1)@s.U).squeeze(1)) # (B,rank) gated projections
        return s.h(torch.cat([z,inter],1)), g, s.theta
def train(Xtr,Ytr,seed=0,epochs=400,lr=2e-3,lam=3e-3,device=os.environ.get('SG_DEV','cpu'),rank=6,hidden=128):
    torch.manual_seed(seed)
    m=SparseGateNet(Xtr.shape[1],rank,hidden).to(device)
    opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=1e-4)
    Xt=torch.tensor((Xtr-MU)/SD,dtype=torch.float32,device=device); Yt=torch.tensor(Ytr,dtype=torch.float32,device=device)
    mu=Yt.mean(0,keepdim=True); sd=Yt.std(0,keepdim=True)+1e-6; Yn=(Yt-mu)/sd
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    for ep in range(epochs):
        perm=torch.randperm(len(Xt),device=device)
        for i in range(0,len(perm),128):
            j=perm[i:i+128]; out,g,th=m(Xt[j])
            loss=(out-Yn[j]).abs().mean()+lam*torch.sigmoid(th).abs().mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sch.step()
    return m,mu,sd
def predict(m,mu,sd,Xq,device=os.environ.get('SG_DEV','cpu')):
    with torch.no_grad():
        out,g,th=m(torch.tensor((Xq-MU)/SD,dtype=torch.float32,device=device))
        return (out*sd+mu).cpu().numpy(), torch.sigmoid(th).cpu().numpy()
if __name__=='__main__':
    rank=int(sys.argv[1]) if len(sys.argv)>1 else 6
    lam=float(sys.argv[2]) if len(sys.argv)>2 else 3e-3
    for f in range(3):
        va=folds['dev%d_idx'%f]; Yva=folds['dev%d_y'%f]; BASE=folds['dev%d_base'%f]
        tr=np.concatenate([folds['dev%d_idx'%g] for g in range(3) if g!=f])
        outs=[]; gates=[]
        for sd in (11,22,33):
            m,mu,sd_=train(X[tr],Y[tr],seed=sd,rank=rank,lam=lam)
            p,g=predict(m,mu,sd_,X[va]); outs.append(p); gates.append(g)
        P=np.mean(outs,0); G=np.mean(gates,0)
        line=[]
        for tname,ti in (('iron',0),('time',1)):
            base=BASE[:,ti]; yv=Yva[:,ti]; pr=P[:,ti]; c=pr-(pr.mean()-base.mean())
            gain=max(wm(base,yv)-wm((1-w)*base+w*c,yv) for w in (0.05,0.1,0.2,0.3,0.5,0.8))
            line.append("%s MAE %.3f (inc %.3f) gain %+.5f"%(tname,np.abs(pr-yv).mean(),np.abs(base-yv).mean(),gain))
        top=np.argsort(-G)[:6]
        print("SPARSE-GATE fold%d rank=%d lam=%.4f | %s | top features: %s"%(f,rank,lam," | ".join(line),
              ", ".join("%s(%.2f)"%(NAMES[i],G[i]) for i in top)),flush=True)
    print("DONE rank=%d lam=%.4f"%(rank,lam),flush=True)
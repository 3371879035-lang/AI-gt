"""Dreamed structures A: Deep Boosted MLP (stage-wise residual fitting with shrinkage).
         Structure B: feature-group MoE with learned router + cross-expert attention."""
import os, sys, time, json, csv
import numpy as np, torch, torch.nn as nn
torch.set_num_threads(int(os.environ.get("TORCH_THREADS","6")))
D='/root/autodl-tmp/kit/data'
def feats(p, spout_from=None):
    with open(p,encoding='utf-8-sig',newline='') as fh:
        r=csv.reader(fh); hdr=next(r); rows=[x for x in r if x]
    A=np.array([[float(v) for v in x[1:]] for x in rows],dtype=np.float32)
    if spout_from is not None:
        with open(spout_from,encoding='utf-8-sig',newline='') as fh:
            rr=csv.DictReader(fh); sp=np.array([[float(x['spout_no'])] for x in rr],dtype=np.float32)
        A=np.hstack([A,sp])
    return A
def labs(p):
    with open(p,encoding='utf-8-sig',newline='') as fh:
        r=csv.DictReader(fh); return np.array([[float(x['tap_iron']),float(x['tap_time_len'])] for x in r],dtype=np.float32)
X=feats(D+'/train_features.csv', D+'/train_samples.csv'); Y=labs(D+'/train_samples.csv')
z=np.load(D+'/yardstick.npz'); folds={k:z[k] for k in z.files}
MU=X.mean(0); SD=X.std(0)+1e-9
def wm(p,y): return float(np.abs(p-y).sum()/np.abs(y).sum())
GROUPS={"press":[0,1,2,3,10,11,12],"temp":[4,5,14,15],"chem":[6,7,8,9,16,17,18,19],"flow":[20,21],"misc":[13]}
class Expert(nn.Module):
    def __init__(s,d_in,h=64):
        super().__init__(); s.f=nn.Sequential(nn.Linear(d_in,h),nn.GELU(),nn.Linear(h,h),nn.GELU())
    def forward(s,x): return s.f(x)
class MoE(nn.Module):
    def __init__(s,ng=None,h=64,out=2):
        super().__init__(); ng=ng or len(GROUPS)
        s.experts=nn.ModuleList([Expert(len(v),h) for v in GROUPS.values()])
        s.router=nn.Sequential(nn.Linear(len(GROUPS)*h,ng),nn.Softmax(-1))
        s.attn=nn.MultiheadAttention(h,2,batch_first=True)
        s.head=nn.Sequential(nn.Linear(len(GROUPS)*h,64),nn.GELU(),nn.Linear(64,out))
        s.keys=list(GROUPS)
    def forward(s,x):
        zs=[s.experts[i](x[:,GROUPS[k]]) for i,k in enumerate(s.keys)]
        Z=torch.stack(zs,1)                      # (B,ng,h)
        A,_=s.attn(Z,Z,Z)                        # cross-expert attention
        w=s.router(Z.flatten(1)).unsqueeze(-1)   # (B,ng,1)
        g=(A*w).flatten(1)
        return s.head(g)
class BoostedMLP:
    """stage-wise: p_{k+1} = p_k + lr_k * g_k(x, p_k) ; g_k small MLP"""
    def __init__(s,stages=6,h=128,lr0=0.5,seed=0,device='cuda'):
        torch.manual_seed(seed); s.dev=device; s.lr0=lr0
        s.ps=[]; 
        for k in range(stages):
            s.ps.append(nn.Sequential(nn.Linear(X.shape[1]+2,h),nn.GELU(),nn.Linear(h,h),nn.GELU(),nn.Linear(h,2)).to(device))
    def fit(s,Xtr,Ytr,Xva=None,epochs=250,lr=2e-3):
        Xt=torch.tensor((Xtr-MU)/SD,device=s.dev); Yt=torch.tensor(Ytr,device=s.dev)
        mu=Yt.mean(0,keepdim=True); sd=Yt.std(0,keepdim=True)+1e-6; Yn=(Yt-mu)/sd
        P=torch.zeros_like(Yn)
        for k,g in enumerate(s.ps):
            opt=torch.optim.AdamW(g.parameters(),lr=lr,weight_decay=1e-4)
            for ep in range(epochs):
                idx=torch.randperm(len(Xt),device=s.dev)
                for i in range(0,len(idx),256):
                    j=idx[i:i+256]
                    inp=torch.cat([Xt[j],P[j]],1)
                    out=g(inp); tgt=Yn[j]-P[j]
                    loss=(out-tgt).abs().mean()
                    opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                P=P+s.lr0*g(torch.cat([Xt,P],1))
            s.mu,s.sd=mu,sd
        return s
    def predict(s,Xq):
        Xq_t=torch.tensor((Xq-MU)/SD,device=s.dev); P=torch.zeros(len(Xq),2,device=s.dev)
        with torch.no_grad():
            for g in s.ps: P=P+s.lr0*g(torch.cat([Xq_t,P],1))
        return (P*s.sd+s.mu).cpu().numpy()
def train_moe(Xtr,Ytr,seed=0,epochs=400,device='cuda'):
    torch.manual_seed(seed)
    m=MoE().to(device); opt=torch.optim.AdamW(m.parameters(),lr=2e-3,weight_decay=1e-4)
    Xt=torch.tensor((Xtr-MU)/SD,device=device); Yt=torch.tensor(Ytr,device=device)
    mu=Yt.mean(0,keepdim=True); sd=Yt.std(0,keepdim=True)+1e-6; Yn=(Yt-mu)/sd
    for ep in range(epochs):
        idx=torch.randperm(len(Xt),device=device)
        for i in range(0,len(idx),256):
            j=idx[i:i+256]
            loss=(m(Xt[j])-Yn[j]).abs().mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return m,mu,sd
def pred_moe(m,mu,sd,Xq):
    with torch.no_grad(): 
        return (m(torch.tensor((Xq-MU)/SD,device='cuda'))*sd+mu).cpu().numpy()
which=sys.argv[1]
for f in range(3):
    va=folds["dev%d_idx"%f]; Yva=folds["dev%d_y"%f]; BASE=folds["dev%d_base"%f]
    others=np.concatenate([folds["dev%d_idx"%g] for g in range(3) if g!=f])
    Xtr,Ytr=X[others],Y[others]
    gains={}; stats={}
    for t,ti in (('iron',0),('time',1)):
        yv=Yva[:,ti]; base=BASE[:,ti]
        if which=='boost':
            b=BoostedMLP(stages=6,seed=10+f).fit(Xtr,Ytr,epochs=200)
            pr=b.predict(X[va])[:,ti]
        else:
            m,mu,sd=train_moe(Xtr,Ytr,seed=20+f)
            pr=pred_moe(m,mu,sd,X[va])[:,ti]
        c=pr-(pr.mean()-base.mean())
        g=max(wm(base,yv)-wm((1-w)*base+w*c,yv) for w in (0.05,0.1,0.2,0.3,0.5,0.8))
        gains[t]=g; stats[t]=(float(np.abs(pr-yv).mean()),float(np.abs(base-yv).mean()))
        print("%s %s fold%d: MAE %.3f (inc %.3f) best_gain %+.5f"%(which,t,f,stats[t][0],stats[t][1],g),flush=True)
print("DONE",which,flush=True)
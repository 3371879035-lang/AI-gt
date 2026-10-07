"""Self-trained in-context meta-learner (mini-PFN): predicts a query row from a context set of labelled rows.
Trained from scratch on the official training rows only (episodic). No external weights."""
import os, sys, json, time, math
import numpy as np, torch, torch.nn as nn
torch.set_num_threads(int(os.environ.get("TORCH_THREADS","8")))
D='/root/autodl-tmp/kit/data'
import csv
def feats(p):
    with open(p,encoding='utf-8-sig',newline='') as fh:
        r=csv.reader(fh); hdr=next(r); rows=[x for x in r if x]
    return np.array([[float(v) for v in x[1:]] for x in rows],dtype=np.float32)
def labs(p):
    with open(p,encoding='utf-8-sig',newline='') as fh:
        r=csv.DictReader(fh); return np.array([[float(x['tap_iron']),float(x['tap_time_len'])] for x in r],dtype=np.float32)
X=feats(D+'/train_features.csv'); Y=labs(D+'/train_samples.csv')
XE=feats(D+'/test_features.csv')
z=np.load(D+'/yardstick.npz'); folds={k:z[k] for k in z.files}
dev=[np.asarray(folds['dev%d_idx'%i]) for i in range(3)]
DEV=[np.asarray(folds['dev%d_y'%i]) for i in range(3)]
BASE=[np.asarray(folds['dev%d_base'%i]) for i in range(3)]
MU=X.mean(0); SD=X.std(0)+1e-9
class PFN(nn.Module):
    def __init__(s,d=128,layers=4,heads=4):
        super().__init__()
        s.xe=nn.Sequential(nn.Linear(X.shape[1],d),nn.GELU(),nn.Linear(d,d))
        s.ye=nn.Sequential(nn.Linear(2,d),nn.GELU(),nn.Linear(d,d))
        enc=nn.TransformerEncoderLayer(d,heads,dim_feedforward=2*d,batch_first=True,dropout=0.0,activation='gelu')
        s.tr=nn.TransformerEncoder(enc,layers)
        s.head=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,2))
    def forward(s,ctx_x,ctx_y,q_x):
        c=s.xe(ctx_x)+s.ye(ctx_y); q=s.xe(q_x).unsqueeze(0)
        h=torch.cat([c,q],1)
        o=s.tr(h)
        return s.head(o[:,-1])
def run(epochs=4000,ctx=512,qry=128,lr=3e-4,seed=0,device='cuda'):
    torch.manual_seed(seed); g=torch.Generator().manual_seed(seed)
    m=PFN().to(device); opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    Xt=torch.tensor((X-MU)/SD,device=device); Yt=torch.tensor(Y,device=device)
    t0=time.time()
    for ep in range(epochs):
        perm=torch.randperm(len(Xt),generator=g)
        c=perm[:ctx]; q=perm[ctx:ctx+qry]
        cx,cy=Xt[c],Yt[c]; qx,qy=Xt[q],Yt[q]
        # target normalisation from context (deployable at inference too)
        mu=cy.mean(0,keepdim=True); sd=cy.std(0,keepdim=True)+1e-6
        cy_n=(cy-mu)/sd; qy_n=(qy-mu)/sd
        pred=m(cx.unsqueeze(0),cy_n.unsqueeze(0),qx)
        loss=(pred-qy_n).abs().mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step(); sched.step()
        if (ep+1)%1000==0: print("ep %d loss %.4f [%.0fs]"%(ep+1,float(loss),time.time()-t0),flush=True)
    return m
def predict(m,ctx_idx,qx,device='cuda'):
    cx=torch.tensor((X[ctx_idx]-MU)/SD,device=device)
    cy=torch.tensor(Y[ctx_idx],device=device)
    mu=cy.mean(0,keepdim=True); sd=cy.std(0,keepdim=True)+1e-6
    q=torch.tensor((qx-MU)/SD,device=device)
    with torch.no_grad():
        p=m(cx.unsqueeze(0),((cy-mu)/sd).unsqueeze(0),q)
    return (p*sd+mu).cpu().numpy()
def wm(p,y): return float(np.abs(p-y).sum()/np.abs(y).sum())
if __name__=='__main__':
    mode=sys.argv[1] if len(sys.argv)>1 else 'loo'
    if mode=='loo':
        for f in range(3):
            ctx=np.concatenate([dev[g] for g in range(3) if g!=f])
            m=run(epochs=3000,seed=100+f)
            P=predict(m,ctx,X[dev[f]])
            for t,ti in (('iron',0),('time',1)):
                yv=DEV[f][:,ti]; base=BASE[f][:,ti]; pv=P[:,ti]
                g1=max(wm(base,yv)-wm((1-w)*base+w*(pv-(pv.mean()-base.mean())),yv) for w in (0.1,0.2,0.3,0.5,0.8))
                print("LOO PFN fold%d %s: MAE %.3f (inc %.3f) gain %+.5f"%(f,t,np.abs(pv-yv).mean(),np.abs(base-yv).mean(),g1),flush=True)
    else:  # final: train on all rows, predict test
        m=run(epochs=4000,seed=777)
        P=predict(m,np.arange(len(X)),XE)
        np.save('/root/autodl-tmp/kit/pfn_test.npy',P)
        print("saved pfn_test.npy",P.shape,flush=True)
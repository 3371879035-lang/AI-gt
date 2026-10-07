"""DREAM-NAS: self-generated structure search with a GRPO-style policy update.
Self-contained, self-trained only (no pretrained weights). Runs on CUDA or CPU.
Usage: python dream_nas.py --scope iron --iters 30 --batch 8 --device cuda --out Z:/GPU_OUT
"""
import os, sys, json, math, time, argparse, random
from pathlib import Path
import numpy as np

def get_args():
    p=argparse.ArgumentParser()
    p.add_argument("--scope",default="iron",choices=["iron","time","both"])
    p.add_argument("--iters",type=int,default=20)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--device",default="cuda")
    p.add_argument("--data",default="data")
    p.add_argument("--out",default="out")
    p.add_argument("--seed",type=int,default=1234)
    p.add_argument("--search_folds",default="dev0,dev1")
    p.add_argument("--hrs",type=float,default=6.0)
    p.add_argument("--epochs",type=int,default=300)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--export_cfg",default="")
    p.add_argument("--verify_cfg",default="")
    return p.parse_args()

# ---------------- search space ----------------
SPACE={
 "width":[64,128,256,384,512,768,1024],
 "depth":[2,3,4,5,6],
 "lr":[3e-4,7e-4,1.5e-3,3e-3],
 "wd":[0.0,1e-4,1e-3,1e-2,3e-2],
 "batch":[64,128,256,512],
 "input_noise":[0.0,0.01,0.03,0.06],
 "mixup":[0.0,0.1,0.25,0.4],
 "ema":[0.0,0.99,0.999],
 "t_off":[0.0,200.0,400.0],
 "t_scale":[100.0,500.0],
 "dropout":[0.0,0.05,0.15],
 "act":["gelu","silu","relu"],
 "target":["direct","resid"],
 "arch":["plain","resnet","ln","ln_resnet"],
 "loss":["l1","huber","l2"],
 "feat":["all","top12"],
 "ftrans":["none","log1p","sqrt","rank","power2"],
 "spoutnorm":[0,1],
}
class Policy:
    """UCB1 exploration controller (Dream-RSI: improved from replay, deployed to real search).
    Per gene-value bandit: mean reward + c*sqrt(log N / n). eps-greedy floor keeps new directions alive."""
    def __init__(self,space,seed=0,c=0.6,eps=0.15):
        self.space=space; self.keys=list(space)
        self.n={k:np.zeros(len(space[k])) for k in self.keys}
        self.s={k:np.zeros(len(space[k])) for k in self.keys}
        self.N=0; self.c=c; self.eps=eps
        self.rng=np.random.default_rng(seed)
    def sample(self,temp=1.0):
        cfg={}
        for k in self.keys:
            m=len(self.space[k])
            if self.N<m*2 or self.rng.random()<self.eps:
                cfg[k]=int(self.rng.integers(m)); continue
            n=np.maximum(self.n[k],1); mu=self.s[k]/n
            ucb=mu+self.c*np.sqrt(np.log(self.N+2)/n)
            cfg[k]=int(np.argmax(ucb))
        return cfg
    def update(self,samples,advs):
        """online bandit update: attribute the group-relative advantage to each chosen value"""
        self.N+=1
        for cfg,a in zip(samples,advs):
            for k in self.keys:
                self.n[k][cfg[k]]+=1
                self.s[k][cfg[k]]+=float(a)

# ---------------- data ----------------
def load_data(d):
    """Robust loader: id column may be string; returns (Xtr, Ytr(2 cols), Xte)."""
    import csv
    d=Path(d)
    def feats(p):
        with p.open(encoding="utf-8-sig",newline="") as fh:
            r=csv.reader(fh); hdr=next(r); rows=[row for row in r if row]
        A=np.array([[float(v) for v in row[1:]] for row in rows],dtype=np.float32)
        return A,hdr[1:]
    def labels(p):
        with p.open(encoding="utf-8-sig",newline="") as fh:
            r=csv.DictReader(fh); return np.array([[float(x["tap_iron"]),float(x["tap_time_len"])] for x in r],dtype=np.float32)
    Xtr,_=feats(d/"train_features.csv"); Ytr=labels(d/"train_samples.csv"); Xte,_=feats(d/"test_features.csv")
    return Xtr,Ytr,Xte

# ---------------- model ----------------
class Net:
    pass
class Block(torch.nn.Module if False else object):
    pass
def build_model(torch,cfg,nf,out_dim,device):
    import torch.nn as nn
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.act_name=cfg["act"]; self.arch=cfg.get("arch","plain")
            acts={"gelu":nn.GELU,"silu":nn.SiLU,"relu":nn.ReLU}
            self.acts=nn.ModuleList([acts[self.act_name]() for _ in range(cfg["depth"])])
            self.drop=nn.Dropout(cfg["dropout"]) if cfg["dropout"]>0 else nn.Identity()
            self.lns=nn.ModuleList([nn.LayerNorm(cfg["width"]) if "ln" in self.arch else nn.Identity() for _ in range(cfg["depth"])])
            self.ins=nn.ModuleList(); d=nf
            for i in range(cfg["depth"]):
                self.ins.append(nn.Linear(d,cfg["width"])); d=cfg["width"]
            self.out=nn.Linear(d,out_dim)
            self.proj=nn.Linear(nf,cfg["width"]) if ("resnet" in self.arch) else None
        def forward(self,x):
            h=x
            if self.proj is not None: h=self.proj(x)
            for i in range(cfg["depth"]):
                z=self.ins[i](x if i==0 else h)
                z=self.acts[i](self.lns[i](z)); z=self.drop(z)
                h=z+h if (i>0 and "resnet" in self.arch) else z
            return self.out(h)
    return Net().to(device)

def train_one(cfg,X,Y,Xq,scope,device,seed,epochs=300,patience=60,val=None,base_tr=None,base_q=None):
    import torch
    try: torch.set_num_threads(int(os.environ.get("TORCH_THREADS","2")))
    except Exception: pass
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    cols={"iron":[0],"time":[1],"both":[0,1]}[scope]
    use_res = (cfg.get("target","direct")=="resid") and scope in ("iron","time") and base_tr is not None
    # optional feature subset (top-k by |corr| with the training target)
    if cfg.get("feat","all")=="top12":
        tgt=Y[:,cols].mean(1) if Y.shape[1]>1 else Y[:,0]
        if use_res: tgt=tgt-base_tr
        c=np.abs(np.array([np.corrcoef(X[:,j],tgt)[0,1] for j in range(X.shape[1])]))
        c=np.nan_to_num(c); keep=np.argsort(-c)[:12]; X=X[:,keep]; Xq=Xq[:,keep]
    
    nf=X.shape[1]; out_dim=2 if scope=="both" else 1
    model=build_model(torch,cfg,nf,out_dim,device)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["wd"])
    off=cfg["t_off"]; sc=cfg["t_scale"]
    def enc(Ya):
        Z=Ya[:,cols].copy()
        if use_res: Z=Z-base_tr[:,None]
        Z=(Z-off)/sc
        return torch.tensor(Z,dtype=torch.float32,device=device)
    # input standardisation (fit on training rows only) - critical for conditioning
    mu=X.mean(0,keepdims=True); sd=X.std(0,keepdims=True)+1e-9
    Xs=(X-mu)/sd; Xqs=(Xq-mu)/sd
    ft=cfg.get("ftrans","none")
    if ft!="none":
        if ft=="log1p": f=lambda z: np.log1p(np.abs(z))*np.sign(z)
        elif ft=="sqrt": f=lambda z: np.sqrt(np.abs(z))*np.sign(z)
        elif ft=="rank":
            def f(z):
                r=np.argsort(np.argsort(z,axis=0),axis=0).astype(np.float32)
                return r/(len(z)-1)-0.5
        elif ft=="power2": f=lambda z: z*z
        else: f=lambda z: z
        Xs=f(Xs); Xqs=f(Xqs)
        # re-standardise after transform
        mu2=Xs.mean(0,keepdims=True); sd2=Xs.std(0,keepdims=True)+1e-9
        Xs=(Xs-mu2)/sd2; Xqs=(Xqs-mu2)/sd2
    if int(cfg.get("spoutnorm",0))==1 and Xs.shape[1]>=1:
        # normalise every feature within the spout column (last feature is spout_no in the raw frame order)
        sp=Xs[:,-1]
        grp=np.round(sp).astype(int)
        for g in np.unique(grp):
            m_=grp==g
            if m_.sum()>5:
                Xs[m_]=(Xs[m_]-Xs[m_].mean(0))/(Xs[m_].std(0)+1e-9)
    Xt=torch.tensor(Xs,dtype=torch.float32,device=device); Yt=enc(Y); Xq_t=torch.tensor(Xqs,dtype=torch.float32,device=device)
    n=X.shape[0]; bs=min(cfg["batch"],n)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    rng=np.random.default_rng(seed)
    ema_params=[p.detach().clone() for p in model.parameters()] if cfg.get("ema",0)>0 else []
    best=None; best_state=None; bad=0
    for ep in range(epochs):
        model.train()
        perm=rng.permutation(n)
        for i in range(0,n,bs):
            idx=perm[i:i+bs]
            xb=Xt[idx]; yb=Yt[idx]
            if cfg["input_noise"]>0: xb=xb+torch.randn_like(xb)*cfg["input_noise"]
            if cfg["mixup"]>0:
                lam=float(rng.beta(cfg["mixup"],cfg["mixup"])); j=torch.randperm(len(idx),device=device)
                xb=lam*xb+(1-lam)*xb[j]; yb=lam*yb+(1-lam)*yb[j]
            pred=model(xb)
            if pred.dim()==1: pred=pred.unsqueeze(1)
            r=pred-yb
            if cfg.get("loss","l1")=="l1": loss=r.abs().mean()
            elif cfg["loss"]=="l2": loss=(r**2).mean()
            else:
                a=1.0; loss=torch.where(r.abs()<=a, 0.5*r**2, a*(r.abs()-0.5*a)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            if cfg.get("ema",0)>0:
                with torch.no_grad():
                    for pe,pm in zip(ema_params,model.parameters()):
                        pe.mul_(cfg["ema"]).add_(pm,alpha=1-cfg["ema"])
        sched.step()
        if val is not None and ep%10==9:
            model.eval()
            with torch.no_grad():
                pq=model(Xq_t)
                if pq.dim()==1: pq=pq.unsqueeze(1)
                v=float((pq-val).abs().mean())
            if best is None or v<best-1e-4: best, best_state, bad = v, {k:v0.clone() for k,v0 in model.state_dict().items()}, 0
            else:
                bad+=1
                if bad*10>=patience: break
    if best_state is not None: model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p=model(Xq_t).cpu().numpy()
    if p.ndim==1: p=p[:,None]
    p=p*sc+off
    if use_res: p=p+base_q[:,None]
    return p, float(best) if best is not None else None

def wmape(p,y): return float(np.abs(p-y).sum()/np.abs(y).sum())

def main():
    a=get_args()
    t0=time.time(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True); op=str(out)
    if a.smoke:
        SPACE["width"]=[32,64]; SPACE["depth"]=[2,3]; SPACE["batch"]=[64,128]
        SPACE["act"]=["gelu","silu"]; SPACE["t_off"]=[0.0,200.0]; SPACE["t_scale"]=[500.0]
        SPACE["dropout"]=[0.0]
    X,Y,XE=load_data(a.data)
    yard=Path(a.data)/"yardstick.npz"
    z=np.load(str(yard)); folds={k:z[k] for k in z.files}
    _B=np.load(str(Path(a.data)/"base.npz"))
    BASE={"iron":(_B["iron_train"],_B["iron_test"]),"time":(_B["time_train"],_B["time_test"])}
    
    if a.verify_cfg:
        C=json.loads(Path(a.verify_cfg).read_text(encoding="utf-8")); sc=a.scope
        col=1 if sc=="time" else 0
        rep={}; preds={}
        for i in range(3):
            va=folds["dev%d_idx"%i]; yv=folds["dev%d_y"%i][:,col]; base=folds["dev%d_base"%i][:,col]
            m=np.ones(len(X),bool); m[va]=False
            btr,btq=(BASE[sc] if sc in BASE else (None,None))
            bq=base if (btr is not None and C.get("target")=="resid") else None
            _ps=[]
            for _sd in (7000+i, 7100+i, 7200+i):
                pr_,_=train_one(C,X[m],Y[m],X[va],sc,a.device,_sd,epochs=a.epochs,patience=9999,val=None,
                                base_tr=(btr[m] if btr is not None else None), base_q=bq)
                _ps.append(pr_[:,0])
            pv=np.mean(_ps,0)
            bg={}
            for w in (0.1,0.2,0.3,0.4,0.5):
                c=pv-(pv.mean()-base.mean()); b=(1-w)*base+w*c
                bg[w]=float(wmape(base,yv)-wmape(b,yv))
            bw=max(bg,key=bg.get)
            rep["dev%d"%i]={"wmape_cand":wmape(pv,yv),"wmape_base":wmape(base,yv),"blend_best_w":bw,"blend_gain":bg[bw]}
            preds["dev%d"%i]={"pred":pv,"idx":va}
            print("VERIFY dev%d cand %.5f base %.5f best_w %.1f gain %+.5f"%(i,rep["dev%d"%i]["wmape_cand"],rep["dev%d"%i]["wmape_base"],bw,bg[bw]),flush=True)
        np.savez_compressed(op+"/verify.npz",**{k:v for d in preds.values() for k,v in d.items()})
        json.dump(rep,open(op+"/verify.json","w"),indent=1)
        # export test predictions (train on all rows)
        for s in range(int(os.environ.get("EXPORT_SEEDS","3"))):
            btr,btq=(BASE[sc] if sc in BASE else (None,None))
            pt,_=train_one(C,X,Y,XE,sc,a.device,8000+s,epochs=a.epochs,patience=9999,val=None,
                           base_tr=btr, base_q=btq)
            np.save(op+"/test_%d.npy"%s,pt)
        print("verify+export done",flush=True); return
    
    if a.export_cfg:
        cfg=json.loads(Path(a.export_cfg).read_text(encoding="utf-8"))
        for i in range(int(os.environ.get("EXPORT_SEEDS","3"))):
            btr,btq=(BASE[a.scope] if a.scope in BASE else (None,None))
            p,_=train_one(cfg,X,Y,XE,a.scope,a.device,1234+i,epochs=a.epochs,patience=9999,val=None,
                          base_tr=btr, base_q=btq)
            np.save(op.join("export_%d_%s.npy"%(i,a.scope)),p)
        print("exported %d runs -> export_*.npy"%int(os.environ.get("EXPORT_SEEDS","3")),flush=True)
        return
    yard=Path(a.data)/"yardstick.npz"
    search=[int(s[3:]) for s in a.search_folds.split(",")]
    pol=Policy(SPACE,seed=a.seed); log=[]
    # --- controller hand-off: if <out>.seedcfg exists, seed the policy with that config (real cloning)
    _seedcfg=Path(str(out)+".seedcfg")
    if _seedcfg.exists():
        try:
            _c=json.loads(_seedcfg.read_text(encoding="utf-8"))
            for k,v in _c.items():
                if k in SPACE and v in SPACE[k]:
                    i=SPACE[k].index(v)
                    pol.n[k][i]=max(pol.n[k][i],3); pol.s[k][i]=max(pol.s[k][i],0.30)  # strong prior on the clone
            pol.N=max(pol.N,50)
            print("seeded with controller config: %s"%json.dumps(_c,sort_keys=True)[:120],flush=True)
        except Exception as e:
            print("seedcfg ignored: %s"%e,flush=True)
    gen=0
    while (time.time()-t0)<a.hrs*3600 and gen<a.iters:
        gen+=1
        cfgs=[pol.sample(temp=max(0.6,1.0-0.03*gen)) for _ in range(a.batch)]
        rewards=[]; details=[]; _t_cand=time.time()
        for ci,cidx in enumerate(cfgs):
            cfg={k:SPACE[k][v] for k,v in cidx.items()}
            sc=cfg["t_scale"]; off=cfg["t_off"]
            fold_rewards=[]; bl={}
            for fi in search:
                va=folds["%s_idx"%("dev%d"%fi)]; yv=folds["%s_y"%("dev%d"%fi)]
                col=1 if a.scope=="time" else 0
                m=np.ones(len(X),bool); m[va]=False
                btr,btq=(BASE[a.scope] if a.scope in BASE else (None,None))
                bq=folds["%s_base"%("dev%d"%fi)][:,col] if (btr is not None and cfg.get("target")=="resid") else None
                pred,vm=train_one(cfg,X[m],Y[m],X[va],a.scope,a.device,a.seed+ci*17+fi,
                                  epochs=a.epochs, patience=40, val=None,
                                  base_tr=(btr[m] if btr is not None else None), base_q=bq)
                col=1 if a.scope=="time" else 0
                base=folds["%s_base"%("dev%d"%fi)][:,col]
                yy=yv[:,col]
                p=pred[:,0]
                # reward = improvement of the level-aligned best blend over the incumbent
                best=0.0
                for w in (0.05,0.1,0.2,0.3,0.4,0.5):
                    c=p-(p.mean()-base.mean()); b=(1-w)*base+w*c
                    best=max(best, wmape(base,yy)-wmape(b,yy))
                # reward = complementary signal (corr of deviation vs incumbent residual) + realised blend gain
                dev=p-(p.mean()-base.mean()); res=yy-base
                sd=dev.std(); sr=res.std()
                corr=float(((dev-dev.mean())*(res-res.mean())).mean()/(sd*sr+1e-12)) if (sd>1e-12 and sr>1e-12) else 0.0
                corr=max(corr,0.0)
                worse=max(0.0, wmape(p,yy)-wmape(base,yy))
                fold_rewards.append(100.0*best + 0.1*corr - 20.0*worse)
            r=float(np.mean(fold_rewards)); rewards.append(r)
            details.append({"cfg":cfg,"reward":r,"folds":fold_rewards})
            # DreamRSI: log EVERY tested candidate (not just the generation's best) -> full replay world
            try:
                _rec={"gen":gen,"cand":ci,"reward":r,"folds":list(map(float,fold_rewards)),"cfg":cfg,
                      "secs":round(time.time()-_t_cand,2)}
                with open(os.path.join(op,"candidates.jsonl"),"a",encoding="utf-8") as _fh:
                    _fh.write(json.dumps(_rec,ensure_ascii=False)+"\n")
            except Exception:
                pass
        R=np.array(rewards); adv=(R-R.mean())/(R.std()+1e-9)
        pol.update(cfgs,adv)
        order=np.argsort(-R)
        log.append({"gen":gen,"best_reward":float(R[order[0]]),"mean_reward":float(R.mean()),
                    "best":details[order[0]]})
        print("gen %d best %.5f mean %.5f  cfg %s"%(gen,R[order[0]],R.mean(),json.dumps(details[order[0]]["cfg"])),flush=True)
        json.dump({"space":SPACE,"log":log,"ucb":{"n":{k:pol.n[k].tolist() for k in pol.keys},"s":{k:pol.s[k].tolist() for k in pol.keys},"N":pol.N}},
                  open(out/"dream_nas_log.json","w"),indent=1)
    print("DONE gens=%d elapsed=%.0fs"%(gen,time.time()-t0),flush=True)

if __name__=="__main__": main()
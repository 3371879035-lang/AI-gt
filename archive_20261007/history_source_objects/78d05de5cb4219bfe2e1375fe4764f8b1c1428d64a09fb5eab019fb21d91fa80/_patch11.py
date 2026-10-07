from pathlib import Path
p=Path(r"Z:\GPU_KIT\dream_nas.py"); t=p.read_text(encoding="utf-8")
# 1) new genes
t=t.replace(''' "target":["direct","resid"],''',''' "target":["direct","resid"],
 "arch":["plain","resnet","ln","ln_resnet"],
 "loss":["l1","huber","l2"],
 "feat":["all","top12"],''')
# 2) richer model builder
old_build='''def build_model(torch,cfg,nf,out_dim,device):
    import torch.nn as nn
    act={"gelu":nn.GELU(),"silu":nn.SiLU(),"relu":nn.ReLU()}[cfg["act"]]
    layers=[]; d=nf
    for i in range(cfg["depth"]):
        layers.append(nn.Linear(d,cfg["width"])); layers.append(act)
        if cfg["dropout"]>0: layers.append(nn.Dropout(cfg["dropout"]))
        d=cfg["width"]
    layers.append(nn.Linear(d,out_dim))
    return nn.Sequential(*layers).to(device)'''
new_build='''class Block(torch.nn.Module if False else object):
    pass
def build_model(torch,cfg,nf,out_dim,device):
    import torch.nn as nn
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.act_name=cfg["act"]; self.arch=cfg.get("arch","plain")
            acts={"gelu":nn.GELU,"silu":nn.SiLU,"relu":nn.ReLU}
            self.acts=[acts[self.act_name]() for _ in range(cfg["depth"])]
            self.drop=nn.Dropout(cfg["dropout"]) if cfg["dropout"]>0 else nn.Identity()
            self.lns=[nn.LayerNorm(cfg["width"]) if "ln" in self.arch else nn.Identity() for _ in range(cfg["depth"])]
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
    return Net().to(device)'''
assert old_build in t; t=t.replace(old_build,new_build,1)
# 3) feature subset gene + loss + ema inside train_one
t=t.replace('''    # input standardisation (fit on training rows only) - critical for conditioning
    mu=X.mean(0,keepdims=True); sd=X.std(0,keepdims=True)+1e-9''','''    # optional feature subset (top-k by |corr| with the training target)
    if cfg.get("feat","all")=="top12":
        tgt=Y[:,cols].mean(1) if Y.shape[1]>1 else Y[:,0]
        if use_res: tgt=tgt-base_tr
        c=np.abs(np.array([np.corrcoef(X[:,j],tgt)[0,1] for j in range(X.shape[1])]))
        c=np.nan_to_num(c); keep=np.argsort(-c)[:12]; X=X[:,keep]; Xq=Xq[:,keep]
    # input standardisation (fit on training rows only) - critical for conditioning
    mu=X.mean(0,keepdims=True); sd=X.std(0,keepdims=True)+1e-9''')
t=t.replace('''            loss=(pred-yb).abs().mean()
            opt.zero_grad(); loss.backward(); opt.step()''','''            r=pred-yb
            if cfg.get("loss","l1")=="l1": loss=r.abs().mean()
            elif cfg["loss"]=="l2": loss=(r**2).mean()
            else:
                a=1.0; loss=torch.where(r.abs()<=a, 0.5*r**2, a*(r.abs()-0.5*a)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            if cfg.get("ema",0)>0:
                with torch.no_grad():
                    for pe,pm in zip(ema_params,model.parameters()):
                        pe.mul_(cfg["ema"]).add_(pm,alpha=1-cfg["ema"])''')
t=t.replace('''    rng=np.random.default_rng(seed)
    best=None; best_state=None; bad=0''','''    rng=np.random.default_rng(seed)
    ema_params=[p.detach().clone() for p in model.parameters()] if cfg.get("ema",0)>0 else []
    best=None; best_state=None; bad=0''')
# 4) gain-focused reward
t=t.replace('''                fold_rewards.append(best - 0.2*wmape(p,yy))''','''                fold_rewards.append(5.0*best - 0.05*wmape(p,yy))''')
p.write_text(t,encoding="utf-8")
import ast; ast.parse(t); print("v3 (arch/loss/feat genes + gain-focused reward) OK")
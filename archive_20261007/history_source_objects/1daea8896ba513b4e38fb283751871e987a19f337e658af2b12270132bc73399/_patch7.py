from pathlib import Path
p=Path(r"Z:\GPU_KIT\dream_nas.py"); t=p.read_text(encoding="utf-8")
# 1) target gene
t=t.replace(''' "act":["gelu","silu","relu"],''',''' "act":["gelu","silu","relu"],
 "target":["direct","resid"],''')
# 2) load base columns
t=t.replace('''    X,Y,XE=load_data(a.data)
    if a.export_cfg:''','''    X,Y,XE=load_data(a.data)
    _B=np.load(str(Path(a.data)/"base.npz"))
    BASE={"iron":(_B["iron_train"],_B["iron_test"]),"time":(_B["time_train"],_B["time_test"])}
    if a.export_cfg:''')
# 3) train_one signature + residual handling
t=t.replace('''def train_one(cfg,X,Y,Xq,scope,device,seed,epochs=300,patience=60,val=None):''','''def train_one(cfg,X,Y,Xq,scope,device,seed,epochs=300,patience=60,val=None,base_tr=None,base_q=None):''')
t=t.replace('''    cols={"iron":[0],"time":[1],"both":[0,1]}[scope]
    off=cfg["t_off"]; sc=cfg["t_scale"]''','''    cols={"iron":[0],"time":[1],"both":[0,1]}[scope]
    use_res = (cfg.get("target","direct")=="resid") and scope in ("iron","time") and base_tr is not None
    off=cfg["t_off"]; sc=cfg["t_scale"]''')
t=t.replace('''    def enc(Ya):
        Z=Ya[:,cols].copy()
        Z=(Z-off)/sc
        return torch.tensor(Z,dtype=torch.float32,device=device)''','''    def enc(Ya):
        Z=Ya[:,cols].copy()
        if use_res: Z=Z-base_tr[:,None]
        Z=(Z-off)/sc
        return torch.tensor(Z,dtype=torch.float32,device=device)''')
t=t.replace('''    if p.ndim==1: p=p[:,None]
    return p*sc+off, float(best) if best is not None else None''','''    if p.ndim==1: p=p[:,None]
    p=p*sc+off
    if use_res: p=p+base_q[:,None]
    return p, float(best) if best is not None else None''')
# 4) pass bases inside the search loop
t=t.replace('''                pred,vm=train_one(cfg,X[m],Y[m],X[va],a.scope,a.device,a.seed+ci*17+fi,
                                  epochs=a.epochs, patience=40, val=None)''','''                btr,btq=(BASE[a.scope] if a.scope in BASE else (None,None))
                pred,vm=train_one(cfg,X[m],Y[m],X[va],a.scope,a.device,a.seed+ci*17+fi,
                                  epochs=a.epochs, patience=40, val=None,
                                  base_tr=(btr[m] if btr is not None else None), base_q=(btq[va] if btq is not None else None))''')
# 5) export/verify paths also pass bases
t=t.replace('''            pr,_=train_one(C,X[m],Y[m],X[va],sc,a.device,7000+i,epochs=a.epochs,patience=9999,val=None)''','''            btr,btq=(BASE[sc] if sc in BASE else (None,None))
            pr,_=train_one(C,X[m],Y[m],X[va],sc,a.device,7000+i,epochs=a.epochs,patience=9999,val=None,
                           base_tr=(btr[m] if btr is not None else None), base_q=(btq[va] if btq is not None else None))''')
t=t.replace('''            pt,_=train_one(C,X,Y,XE,sc,a.device,8000+s,epochs=a.epochs,patience=9999,val=None)''','''            btr,btq=(BASE[sc] if sc in BASE else (None,None))
            pt,_=train_one(C,X,Y,XE,sc,a.device,8000+s,epochs=a.epochs,patience=9999,val=None,
                           base_tr=btr, base_q=btq)''')
t=t.replace('''            p,_=train_one(cfg,X,Y,XE,a.scope,a.device,1234+i,epochs=a.epochs,patience=9999,val=None)''','''            btr,btq=(BASE[a.scope] if a.scope in BASE else (None,None))
            p,_=train_one(cfg,X,Y,XE,a.scope,a.device,1234+i,epochs=a.epochs,patience=9999,val=None,
                          base_tr=btr, base_q=btq)''')
p.write_text(t,encoding="utf-8")
import ast; ast.parse(t); print("v2 (residual target gene) written, syntax OK")
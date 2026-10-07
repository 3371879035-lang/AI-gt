from pathlib import Path
p=Path(r"Z:\GPU_KIT\dream_nas.py"); t=p.read_text(encoding="utf-8")
t=t.replace('''    p.add_argument("--hrs",type=float,default=6.0)''','''    p.add_argument("--hrs",type=float,default=6.0)
    p.add_argument("--epochs",type=int,default=300)
    p.add_argument("--smoke",action="store_true")''')
t=t.replace('''    X,Y,XE=load_data(a.data)''','''    if a.smoke:
        SPACE["width"]=[32,64]; SPACE["depth"]=[2,3]; SPACE["batch"]=[64,128]
        SPACE["act"]=["gelu","silu"]; SPACE["t_off"]=[0.0,200.0]; SPACE["t_scale"]=[500.0]
        SPACE["dropout"]=[0.0]
    X,Y,XE=load_data(a.data)''')
t=t.replace('''                pred,vm=train_one(cfg,X[m],Y[m],X[va],a.scope,a.device,a.seed+ci*17+fi,
                                  val=((yv[:,1 if a.scope=="time" else 0]-off)/sc)[:,None] if False else None)''','''                pred,vm=train_one(cfg,X[m],Y[m],X[va],a.scope,a.device,a.seed+ci*17+fi,
                                  epochs=a.epochs, patience=40, val=None)''')
p.write_text(t,encoding="utf-8"); print("patched2")
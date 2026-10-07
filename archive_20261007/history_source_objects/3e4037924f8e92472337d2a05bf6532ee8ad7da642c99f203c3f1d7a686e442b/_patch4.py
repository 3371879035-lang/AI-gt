from pathlib import Path
p=Path(r"Z:\GPU_KIT\dream_nas.py"); t=p.read_text(encoding="utf-8")
# add export mode: --export_cfg cfg.json -> train on ALL train rows, predict test, save npz
t=t.replace('''    p.add_argument("--smoke",action="store_true")''','''    p.add_argument("--smoke",action="store_true")
    p.add_argument("--export_cfg",default="")''')
t=t.replace('''    X,Y,XE=load_data(a.data)''','''    X,Y,XE=load_data(a.data)
    if a.export_cfg:
        cfg=json.loads(Path(a.export_cfg).read_text(encoding="utf-8"))
        for i in range(int(os.environ.get("EXPORT_SEEDS","3"))):
            p,_=train_one(cfg,X,Y,XE,a.scope,a.device,1234+i,epochs=a.epochs,patience=9999,val=None)
            np.save(op.join("export_%d_%s.npy"%(i,a.scope)),p)
        print("exported %d runs -> export_*.npy"%int(os.environ.get("EXPORT_SEEDS","3")),flush=True)
        return''')
t=t.replace('''    t0=time.time(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)''','''    t0=time.time(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True); op=str(out)''')
p.write_text(t,encoding="utf-8"); print("export mode added")
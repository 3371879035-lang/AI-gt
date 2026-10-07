from pathlib import Path
p=Path(r"Z:\GPU_KIT\dream_nas.py"); t=p.read_text(encoding="utf-8")
t=t.replace('''    p.add_argument("--export_cfg",default="")''','''    p.add_argument("--export_cfg",default="")
    p.add_argument("--verify_cfg",default="")''')
old='''    if a.export_cfg:'''
new='''    if a.verify_cfg:
        C=json.loads(Path(a.verify_cfg).read_text(encoding="utf-8")); sc=a.scope
        col=1 if sc=="time" else 0
        rep={}; preds={}
        for i in range(3):
            va=folds["dev%d_idx"%i]; yv=folds["dev%d_y"%i][:,col]; base=folds["dev%d_base"%i][:,col]
            m=np.ones(len(X),bool); m[va]=False
            pr,_=train_one(C,X[m],Y[m],X[va],sc,a.device,7000+i,epochs=a.epochs,patience=9999,val=None)
            pv=pr[:,0]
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
            pt,_=train_one(C,X,Y,XE,sc,a.device,8000+s,epochs=a.epochs,patience=9999,val=None)
            np.save(op+"/test_%d.npy"%s,pt)
        print("verify+export done",flush=True); return
    if a.export_cfg:'''
assert old in t
t=t.replace(old,new,1)
p.write_text(t,encoding="utf-8")
import ast; ast.parse(t); print("verify mode added, syntax OK")
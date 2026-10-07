from pathlib import Path
p=Path(r"Z:\GPU_KIT\dream_nas.py"); t=p.read_text(encoding="utf-8")
old='''            bq=base if (btr is not None and C.get("target")=="resid") else None
            pr,_=train_one(C,X[m],Y[m],X[va],sc,a.device,7000+i,epochs=a.epochs,patience=9999,val=None,
                           base_tr=(btr[m] if btr is not None else None), base_q=bq)
            pv=pr[:,0]'''
new='''            bq=base if (btr is not None and C.get("target")=="resid") else None
            _ps=[]
            for _sd in (7000+i, 7100+i, 7200+i):
                pr_,_=train_one(C,X[m],Y[m],X[va],sc,a.device,_sd,epochs=a.epochs,patience=9999,val=None,
                                base_tr=(btr[m] if btr is not None else None), base_q=bq)
                _ps.append(pr_[:,0])
            pv=np.mean(_ps,0)'''
assert old in t; t=t.replace(old,new,1)
p.write_text(t,encoding="utf-8"); import ast; ast.parse(t); print("verify now uses 3-seed average")
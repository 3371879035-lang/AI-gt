from pathlib import Path
p=Path(r"Z:\GPU_KIT\dream_nas.py"); t=p.read_text(encoding="utf-8")
# search loop
old1='''                btr,btq=(BASE[a.scope] if a.scope in BASE else (None,None))
                pred,vm=train_one(cfg,X[m],Y[m],X[va],a.scope,a.device,a.seed+ci*17+fi,
                                  epochs=a.epochs, patience=40, val=None,
                                  base_tr=(btr[m] if btr is not None else None), base_q=(btq[va] if btq is not None else None))'''
new1='''                btr,btq=(BASE[a.scope] if a.scope in BASE else (None,None))
                bq=folds["%s_base"%("dev%d"%fi)][:,col] if (btr is not None and cfg.get("target")=="resid") else None
                pred,vm=train_one(cfg,X[m],Y[m],X[va],a.scope,a.device,a.seed+ci*17+fi,
                                  epochs=a.epochs, patience=40, val=None,
                                  base_tr=(btr[m] if btr is not None else None), base_q=bq)'''
assert old1 in t; t=t.replace(old1,new1,1)
# verify loop
old2='''            btr,btq=(BASE[sc] if sc in BASE else (None,None))
            pr,_=train_one(C,X[m],Y[m],X[va],sc,a.device,7000+i,epochs=a.epochs,patience=9999,val=None,
                           base_tr=(btr[m] if btr is not None else None), base_q=(btq[va] if btq is not None else None))'''
new2='''            btr,btq=(BASE[sc] if sc in BASE else (None,None))
            bq=base if (btr is not None and C.get("target")=="resid") else None
            pr,_=train_one(C,X[m],Y[m],X[va],sc,a.device,7000+i,epochs=a.epochs,patience=9999,val=None,
                           base_tr=(btr[m] if btr is not None else None), base_q=bq)'''
assert old2 in t; t=t.replace(old2,new2,1)
p.write_text(t,encoding="utf-8")
import ast; ast.parse(t); print("fixed base_q wiring, syntax OK")
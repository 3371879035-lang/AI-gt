import os,sys
import numpy as np
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
sys.path.insert(0,r"Z:\driver")
import optuna_recipe as OR
D=OR.D; core=OR.core; BASE=OR.BASE; FOLDS=OR.FOLDS; x=OR.x; y=OR.y
cfg=dict(BASE)
cfg.update({"width":24,"depth":3,"learning_rate":4.2735298098695105e-04,"weight_decay":3.4240531346530693e-03,"aux_weight":0.23866673023398333,"batch_size":256,"epochs":700,"patience":60,"min_epochs":60,"inner_fraction":0.2538394822676289,"quantiles":[0.05,0.5,0.95]})
out=[]
for seed in (700001,700002,700003):
    m=[]
    for f in ("dev0","dev1","dev2"):
        va=FOLDS[f]; mask=np.ones(len(x),bool); mask[va]=False
        pred,meta=D.fit_predict(cfg,x[mask],y[mask],x[va],seed=seed,feature_names=core.ALL_FEATURES)
        m.append(float(np.abs(y[va,1]-np.asarray(pred[:,1],float)).mean()))
    out.append(float(np.mean(m))); print("seed",seed,"foldMAE %.5f"%out[-1],flush=True)
print("INDEP mean %.5f std %.5f min %.5f max %.5f"%(np.mean(out),np.std(out),np.min(out),np.max(out)))
print("optuna best one-trial 4.64950; stated c8 baseline 4.6518")

import numpy as np, sys, csv, json, time
sys.path.insert(0, r"Z:\driver")
from _common import load_all
from pathlib import Path
import lightgbm as lgb
from catboost import CatBoostRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import QuantileTransformer
import verified_eval as VE
Z=Path("Z:/")
X,names,Y,parent_t,cover,folds,n=load_all()
MS,M6,MEM,MDV,PARTS = VE._build()
ens_mean = MEM.mean(0); ens_med = np.median(MEM,0)   # on SUB rows
print("reference: M6 %.4f  MDV %.4f  MEM-mean %.4f  MEM-median %.4f  best-single %.4f" % (
  np.abs(M6-Y[VE.SUB,1]).mean(), np.abs(MDV-Y[VE.SUB,1]).mean(), np.abs(ens_mean-Y[VE.SUB,1]).mean(),
  np.abs(ens_med-Y[VE.SUB,1]).mean(), min(np.abs(MEM[i]-Y[VE.SUB,1]).mean() for i in range(len(MEM)))), flush=True)
def fit_all(Ftr,ytr):
    M={}
    M["lgb_l1"]=lgb.LGBMRegressor(objective="regression_l1",n_estimators=700,learning_rate=0.03,num_leaves=31,
        min_child_samples=20,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,n_jobs=4,random_state=7,verbose=-1).fit(Ftr,ytr)
    M["lgb_q50"]=lgb.LGBMRegressor(objective="quantile",alpha=0.5,n_estimators=700,learning_rate=0.03,num_leaves=31,
        min_child_samples=20,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,n_jobs=4,random_state=8,verbose=-1).fit(Ftr,ytr)
    M["cat_mae"]=CatBoostRegressor(loss_function="MAE",iterations=800,learning_rate=0.05,depth=6,l2_leaf_reg=3.0,
        verbose=0,thread_count=4,random_seed=7,allow_writing_files=False).fit(Ftr,ytr)
    M["cat_q50"]=CatBoostRegressor(loss_function="Quantile:alpha=0.5",iterations=800,learning_rate=0.05,depth=6,
        l2_leaf_reg=3.0,verbose=0,thread_count=4,random_seed=8,allow_writing_files=False).fit(Ftr,ytr)
    M["hgb_l1"]=HistGradientBoostingRegressor(loss="absolute_error",max_iter=500,learning_rate=0.05,max_leaf_nodes=31,
        min_samples_leaf=20,l2_regularization=1.0,random_state=7).fit(Ftr,ytr)
    M["et_l1"]=ExtraTreesRegressor(n_estimators=300,criterion="absolute_error",min_samples_leaf=5,n_jobs=4,random_state=7).fit(Ftr,ytr)
    M["knn25"]=KNeighborsRegressor(n_neighbors=25,weights="distance",n_jobs=4).fit(Ftr,ytr)
    M["knn100"]=KNeighborsRegressor(n_neighbors=100,weights="distance",n_jobs=4).fit(Ftr,ytr)
    qt=QuantileTransformer(output_distribution="normal",n_quantiles=500,random_state=0).fit(Ftr)
    M["ridge"]=Ridge(alpha=3.0).fit(qt.transform(Ftr),ytr)
    return M
out={}
for f in ("dev0","dev1","dev2"):
    tr=np.asarray(folds[f]["train"]); va=np.asarray(folds[f]["valid"]); t0=time.time()
    ytr,yva=Y[tr,1],Y[va,1]; par=parent_t[va]
    base=float(np.abs(par-yva).mean())
    epar=par-yva
    print("\n=== %s n=%d/%d parent(M6) %.4f  WMAPE %.6f  bias %+0.3f" % (f,len(tr),len(va),base,np.abs(epar).sum()/np.abs(yva).sum(),epar.mean()), flush=True)
    M=fit_all(X[tr]+0*np.hstack([X[tr],np.zeros((len(tr),1))]),ytr) if False else fit_all(X[tr],ytr)
    out[f]={"parent":base}
    for k,m in M.items():
        p=m.predict(X[va]); e=p-yva; mae=float(np.abs(e).mean()); corr=float(np.corrcoef(e,epar)[0,1])
        line="  %-8s MAE %7.4f (%+6.4f) corr %+0.4f"%(k,mae,mae-base,corr)
        for w in (0.9,0.8,0.7,0.5):
            wm=float(np.abs(w*par+(1-w)*p-yva).mean()); line+=" | w%.1f %7.4f%+6.4f"%(w,wm,wm-base)
        print(line, flush=True)
        out[f][k]={"mae":mae,"corr":corr,"w0.9":float(np.abs(0.9*par+0.1*p-yva).mean()),
                   "w0.7":float(np.abs(0.7*par+0.3*p-yva).mean()),"w0.5":float(np.abs(0.5*par+0.5*p-yva).mean())}
    print("  elapsed %.0fs"%(time.time()-t0), flush=True)
    for k in ("lgb_l1","cat_mae","hgb_l1","knn25"):
        if k in out[f]:
            pass
# cross-fold simple average blend of the fresh models that are within 15% of parent
json.dump(out, open(r"Z:\logs\time_bakeoff.json","w"), indent=1, ensure_ascii=False)
print("\nDONE", flush=True)
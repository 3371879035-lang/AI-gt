"""IRON12: tree/linear residual & direct models on [ALL_FEATURES + w07 OOF time feature]."""
import sys, os, json, importlib.util, time
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="4"
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code"); OUT=Z/"research"/"iron12"; OUT.mkdir(parents=True,exist_ok=True)
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc",CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
FOLDS={f:np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
       for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
                     ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
                     ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json"))}
FL=("dev0","dev1","dev2"); LVL=126.24783052173914
P=np.load(str(Z/"research"/"iron_w07_oof.npy")); inc=P[:,0]
feat=P[:,1].copy()
allv=np.unique(np.concatenate([FOLDS[f] for f in FL])); rest=np.setdiff1d(np.arange(len(feat)),allv)
for b in [FOLDS["dev0"],FOLDS["dev1"],FOLDS["dev2"],rest]: feat[b]=feat[b]-(feat[b].mean()-LVL)
XX=np.hstack([X,feat[:,None]])
def wm(p,f):
    va=FOLDS[f]; return float(np.abs(p[va]-Y[va,0]).sum()/np.abs(Y[va,0]).sum())
incw={f:wm(inc,f) for f in FL}
print("incumbent:",{f:round(incw[f],6) for f in FL})
from sklearn.linear_model import Ridge, HuberRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
MU=np.nanmean(XX,0); SD=np.nanstd(XX,0)+1e-9
def models():
    return [("lgbL1",lambda:lgb.LGBMRegressor(objective="regression_l1",n_estimators=600,learning_rate=0.03,num_leaves=31,min_child_samples=20,n_jobs=4,random_state=7,verbose=-1)),
            ("lgbL2",lambda:lgb.LGBMRegressor(n_estimators=600,learning_rate=0.03,num_leaves=31,min_child_samples=20,n_jobs=4,random_state=7,verbose=-1)),
            ("ridge",lambda:Ridge(alpha=10.0)),
            ("huber",lambda:HuberRegressor(alpha=1e-4,max_iter=400)),
            ("knn25",lambda:KNeighborsRegressor(n_neighbors=25,weights="distance")),
            ("et",lambda:ExtraTreesRegressor(n_estimators=300,min_samples_leaf=5,n_jobs=4,random_state=7))]
res={}
for nm,mk in models():
    for target,label in (("direct","d"),("resid","r")):
        preds={}
        for f in FL:
            va=FOLDS[f]; m=np.ones(len(X),bool); m[va]=False
            Zs=(XX-MU)/SD
            tgt=Y[:,0][m] if target=="direct" else (Y[:,0]-inc)[m]
            mod=mk()
            if nm in ("ridge","huber","knn25"): mod.fit(Zs[m],tgt); pr=mod.predict(Zs[va])
            else: mod.fit(XX[m],tgt); pr=mod.predict(XX[va])
            preds[f]=pr if target=="direct" else inc[va]+pr
        for w in (0.1,0.2,0.3,0.4,0.5):
            ds={}
            for f in FL:
                va=FOLDS[f]; b=inc.copy(); b[va]=(1-w)*inc[va]+w*preds[f]
                ds[f]=50.0*(incw[f]-wm(b,f))
            key="%s_%s"%(nm,label)
            res.setdefault(key,{"w":{},"best":None})
            res[key]["w"][w]={k:float(v) for k,v in ds.items()}
            m_=float(np.mean(list(ds.values())))
            if all(v>0 for v in ds.values()) and (res[key]["best"] is None or m_>res[key]["best"][1]): res[key]["best"]=(w,m_,{k:float(v) for k,v in ds.items()})
        base={f:float(np.mean(np.abs(preds[f]-Y[FOLDS[f],0]))) for f in FL}
        print("%-10s %s MAE %s"%(nm,label,{k:round(v,3) for k,v in base.items()}),flush=True)
print()
for k,v in sorted(res.items(),key=lambda kv:-(kv[1]["best"][1] if kv[1]["best"] else -9)):
    print("%-12s best-consistent=%s"%(k,("w=%.1f dS=%+.4f %s"%(v["best"][0],v["best"][1],{kk:round(vv,4) for kk,vv in v["best"][2].items()})) if v["best"] else "none"))
json.dump(res,open(str(OUT/"iron12_res.json"),"w"),indent=1)
print("saved",OUT/"iron12_res.json")
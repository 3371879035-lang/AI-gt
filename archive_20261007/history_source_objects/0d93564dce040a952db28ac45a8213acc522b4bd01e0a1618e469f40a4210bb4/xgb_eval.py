"""XGBoost (untried) as a potential diverse partner: 3-fold standalone + residual corr + blend gain."""
import sys, os, json, glob, time, importlib.util
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="4"
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc", CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
folds={}
for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
              ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
              ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    folds[f]=np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
FL=("dev0","dev1","dev2")
mine={f:[] for f in FL}
for d in ("cfgpool","rndpool","xpool","newpool2","newpool4"):
    for p in sorted(glob.glob(str(Z/"research"/d/"pool"/"*.npz"))):
        bn=os.path.basename(p)
        if "__" not in bn: continue
        tag,seed=bn.split("__")[0],bn.split("__")[1]
        ok=True; v={}
        for f in FL:
            q=os.path.join(os.path.dirname(p),"%s__%s__%s.npz"%(tag,seed,f))
            if not os.path.exists(q): ok=False;break
            a=np.load(q)["time"]
            if len(a)!=len(folds[f]): ok=False;break
            v[f]=a
        if ok and os.path.exists(str(Z/"research"/d/("pred_%s_%s_full.npz"%(tag,seed)))):
            for f in FL: mine[f].append(v[f])
Q={f:np.mean(np.stack(mine[f]),0) for f in FL}
import xgboost as xgb
OUT=Z/"research"/"tabpfn"
cfgs={
 "xgb_mae":   dict(objective="reg:absoluteerror", n_estimators=900, learning_rate=0.03, max_depth=7, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, min_child_weight=5, n_jobs=4, random_state=7, tree_method="hist"),
 "xgb_mae_d": dict(objective="reg:absoluteerror", n_estimators=1800, learning_rate=0.015, max_depth=10, subsample=0.7, colsample_bytree=0.7, reg_lambda=5.0, min_child_weight=2, n_jobs=4, random_state=11, tree_method="hist"),
 "xgb_pseudo":dict(objective="reg:pseudohubererror", huber_slope=1.0, n_estimators=1200, learning_rate=0.03, max_depth=8, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, n_jobs=4, random_state=9, tree_method="hist"),
}
res={}
for name,cfg in cfgs.items():
    for f in FL:
        va=folds[f]; mask=np.ones(len(X),bool); mask[va]=False
        t0=time.time()
        m=xgb.XGBRegressor(**cfg); m.fit(X[mask],Y[mask,1])
        tp=np.asarray(m.predict(X[va]),float).ravel()
        np.save(str(OUT/("%s_%s.npy"%(name,f))), tp)
        T=Y[va,1]; mae=float(np.abs(tp-T).mean()); rho=float(np.corrcoef(tp-T,Q[f]-T)[0,1])
        best=(9e9,None)
        for w in np.arange(0.02,0.51,0.02):
            v_=float(np.abs((1-w)*Q[f]+w*tp-T).mean())-float(np.abs(Q[f]-T).mean())
            if v_<best[0]: best=(v_,round(w,2))
        res["%s_%s"%(name,f)]={"mae":mae,"pool":float(np.abs(Q[f]-T).mean()),"corr":rho,"best_w":best[1],"gain":best[0]}
        print("%-11s %s mae %.4f (pool %.4f) corr %.4f best w=%.2f gain %+.4f [%.0fs]"%(name,f,mae,res["%s_%s"%(name,f)]["pool"],rho,best[1],best[0],time.time()-t0),flush=True)
json.dump(res,open(OUT/"xgb.json","w"),indent=1)
print("DONE",flush=True)
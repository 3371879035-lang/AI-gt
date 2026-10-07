"""IRON13: COMPLIANT iron stackers (no external pretrained weights) on [ALL_FEATURES + aligned OOF time feature]."""
import sys, os, json, importlib.util
os.environ.setdefault("OMP_NUM_THREADS","4")
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc",CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
F={f:np.asarray(json.loads((Z/"repro_repo"/s).read_text(encoding="utf-8"))["fold"]["valid"])
   for f,s in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
               ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
               ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json"))}
FL=("dev0","dev1","dev2"); LVL=126.24783052173914
P=np.load(str(Z/"research"/"iron_w07_oof.npy")); inc=P[:,0].copy(); feat=P[:,1].copy()
allv=np.unique(np.concatenate([F[f] for f in FL])); rest=np.setdiff1d(np.arange(len(feat)),allv)
for b in [F["dev0"],F["dev1"],F["dev2"],rest]: feat[b]=feat[b]-(feat[b].mean()-LVL)
XX=np.hstack([X,feat[:,None]])
def wm(pred,f):
    va=F[f]; return float(np.abs(pred[va]-Y[va,0]).sum()/np.abs(Y[va,0]).sum())
incw={f:wm(inc,f) for f in FL}
MAXA=float(np.abs(inc).max()); print("incumbent iron mean %.3f min %.3f max %.3f"%(inc.mean(),inc.min(),inc.max()))
import lightgbm as lgb
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor
def mk(nm):
    if nm=="lgbL1": return lgb.LGBMRegressor(objective="regression_l1",n_estimators=800,learning_rate=0.03,num_leaves=31,min_child_samples=20,n_jobs=4,random_state=7,verbose=-1)
    if nm=="lgbL2": return lgb.LGBMRegressor(n_estimators=800,learning_rate=0.03,num_leaves=31,min_child_samples=20,n_jobs=4,random_state=7,verbose=-1)
    if nm=="cbMAE": return CatBoostRegressor(loss_function="MAE",iterations=900,learning_rate=0.05,depth=7,l2_leaf_reg=2.0,verbose=0,thread_count=4,random_seed=7,allow_writing_files=False)
    if nm=="ridge": return Ridge(alpha=30.0)
    if nm=="et": return ExtraTreesRegressor(n_estimators=400,min_samples_leaf=5,n_jobs=4,random_state=7)
best=[]
for nm in ("lgbL1","lgbL2","cbMAE","ridge","et"):
    for target in ("direct","resid"):
        preds={}
        for f in FL:
            va=F[f]; m=np.ones(len(X),bool); m[va]=False
            tgt=Y[:,0][m] if target=="direct" else (Y[:,0]-inc)[m]
            mod=mk(nm); mod.fit(XX[m],tgt); pr=np.asarray(mod.predict(XX[va]),float).ravel()
            preds[f]=pr if target=="direct" else inc[va]+pr
        mae={f:float(np.abs(preds[f]-Y[F[f],0]).mean()) for f in FL}
        cons=[]
        for w in (0.05,0.10,0.15,0.20,0.30,0.40,0.50):
            ds={}
            for f in FL:
                va=F[f]; b=inc.copy(); b[va]=(1-w)*inc[va]+w*preds[f]
                ds[f]=50.0*(incw[f]-wm(b,f))
            if all(v>0 for v in ds.values()): cons.append((w,float(np.mean(list(ds.values()))),ds))
        tag="%s_%s"%(nm,target)
        print("%-10s MAE %s | consistent: %s"%(tag,{k:round(v,3) for k,v in mae.items()},
              ("w=%.2f dS=%+.4f %s"%(cons[-1][0],cons[-1][1],{k:round(v,4) for k,v in cons[-1][2].items()})) if cons else "none"))
        if cons:
            w,bestd,ds=max(cons,key=lambda t:t[1]); best.append((tag,w,bestd,ds,preds))
print()
for tag,w,bestd,ds,preds in sorted(best,key=lambda t:-t[2]):
    print("COMPLIANT IRON CANDIDATE: %-12s w=%.2f mean dS=%+.4f %s"%(tag,w,bestd,{k:round(v,4) for k,v in ds.items()}))
    np.save(str(Z/"research"/"iron13"/("cand_%s_dev.npy"%tag)) if False else str(Z/"research"/"iron13_%s.npy"%tag),np.stack([preds[f] for f in FL],0))
print("saved per-fold arrays Z:\\research\\iron13_<tag>.npy")
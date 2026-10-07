"""Track-1: iron attack, done right: L1-objective GBMs + derived features + spout, 3-fold vs champion 20.057."""
import os,sys,json,time,importlib.util,itertools
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code"); OUT=Z/"research"/"day2_iron"
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc", CODE/"data_io.py")
import lightgbm as lgb
from catboost import CatBoostRegressor
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
x=tr[core.ALL_FEATURES].to_numpy(float); y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
FE=list(core.ALL_FEATURES); idx={n:i for i,n in enumerate(FE)}
folds={}
for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
              ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
              ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    folds[f]=np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
FL=("dev0","dev1","dev2")
CH={}
for f in FL:
    CH[f]=(np.load(Z/"repro_repo"/"work/structural_dream_20260927_r11_logsmooth/runs/dev2/champion_development_reference.npz")["pred"][:,0]
           if f=="dev2" else np.load(Z/"repro_repo"/("work/agent_dream_20260927_v4/evidence/r19b/%s/MATCHED.npz"%f))["baseline"][:,0])
CM=float(np.mean([np.abs(CH[f]-y[folds[f],0]).mean() for f in FL]))
print("champion iron ref mean MAE %.4f"%CM,flush=True)
def feats(X,kind):
    A=[X]
    def c(M,n): return M[:,idx[n]] if n in idx else np.zeros(len(M))
    if kind>=1:
        for a,b in (("coal_rate","all_quality"),("oxygen","air_volume"),("hot_air_temp","furnace_top_temp_avg"),("air_speed","air_volume"),("total_press_diff","furnace_top_press")):
            A.append((c(X,a)/(np.abs(c(X,b))+1e-6))[:,None])
    if kind>=2:
        for a,b in (("coal_rate","hot_air_temp"),("oxygen","air_speed"),("total_press_diff","furnace_top_press"),("coke_rate","coal_rate")):
            A.append((c(X,a)*c(X,b))[:,None])
    if kind>=3:
        for n in ("coal_rate","hot_air_temp","air_volume","total_press_diff","oxygen"):
            v=c(X,n); A.append(np.argsort(np.argsort(v))[:,None]/len(v))
    return np.hstack(A)
def ev(model_fn,kind,label):
    per=[]
    for f in FL:
        va=folds[f]; mask=np.ones(len(x),bool); mask[va]=False
        Xa=feats(x,kind)
        m=model_fn(); m.fit(np.hstack([Xa[mask],tr["spout_no"].to_numpy(float)[mask,None]]),y[mask,0])
        p=m.predict(np.hstack([Xa[va],tr["spout_no"].to_numpy(float)[va,None]]))
        per.append(float(np.abs(p-y[va,0]).mean()))
    r={"label":label,"kind":kind,"mae":float(np.mean(per)),"vs_champ":float(np.mean(per))-CM,"per_fold":[round(v,3) for v in per]}
    print("  %-34s mae %.3f (%+.3f) %s"%(label,r["mae"],r["vs_champ"],r["per_fold"]),flush=True)
    return r
res=[]
mk={"lgb_mae":lambda: lgb.LGBMRegressor(objective="regression_l1",n_estimators=800,learning_rate=0.03,num_leaves=63,min_child_samples=10,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,n_jobs=4,random_state=7,verbose=-1),
    "lgb_mae_deep":lambda: lgb.LGBMRegressor(objective="regression_l1",n_estimators=1500,learning_rate=0.015,num_leaves=127,min_child_samples=5,subsample=0.7,subsample_freq=1,colsample_bytree=0.7,n_jobs=4,random_state=11,verbose=-1),
    "cat_mae":lambda: CatBoostRegressor(loss_function="MAE",iterations=1200,learning_rate=0.05,depth=7,l2_leaf_reg=2.0,verbose=0,thread_count=4,random_seed=7,allow_writing_files=False),
    "cat_quant50":lambda: CatBoostRegressor(loss_function="Quantile:alpha=0.5",iterations=1200,learning_rate=0.05,depth=7,l2_leaf_reg=2.0,verbose=0,thread_count=4,random_seed=9,allow_writing_files=False)}
for name,fn in mk.items():
    for kind in (0,1,3):
        try: res.append(ev(fn,kind,"%s+feat%d"%(name,kind)))
        except Exception as e: print("  FAIL %s feat%d: %s"%(name,kind,str(e)[:60]),flush=True)
json.dump({"champion":CM,"results":res},open(OUT/"iron_search2.json","w"),default=str,indent=1)
ok=[r for r in res if "vs_champ" in r]
if ok:
    b=min(ok,key=lambda r:r["vs_champ"]); print("\nBEST: %s mae %.3f (%+.3f vs champion)"%(b["label"],b["mae"],b["vs_champ"]),flush=True)
print("DONE",flush=True)
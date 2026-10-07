"""IRON attack with the SAME method that worked for time: model pool + external partner (TabPFN).
Compare against the champion iron proxy (dev0 20.316 / dev1 20.086 / dev2 19.769, mean 20.057)."""
import sys, os, json, glob, time, importlib.util
os.environ.setdefault("OMP_NUM_THREADS","4")
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code"); OUT=Z/"research"/"iron2"; OUT.mkdir(parents=True,exist_ok=True)
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc", CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
FOLDS={}
for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
              ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
              ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    FOLDS[f]=np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
FL=("dev0","dev1","dev2")
CH={}
for f in FL:
    p=(Z/"repro_repo"/"work/structural_dream_20260927_r11_logsmooth/runs/dev2/champion_development_reference.npz") if f=="dev2" \
      else (Z/"repro_repo"/("work/agent_dream_20260927_v4/evidence/r19b/%s/MATCHED.npz"%f))
    with np.load(p) as z: CH[f]=(z["pred"] if f=="dev2" else z["baseline"])[:,0]
CM={f:float(np.abs(CH[f]-Y[FOLDS[f],0]).mean()) for f in FL}
print("champion iron proxy:",{k:round(v,3) for k,v in CM.items()},"mean %.4f"%np.mean(list(CM.values())),flush=True)
from catboost import CatBoostRegressor
from tabpfn import TabPFNRegressor
CK=r"Z:\models\tabpfn-v2.5-regressor-v2.5_default.ckpt"
res={}
for f in FL:
    va=FOLDS[f]; mask=np.ones(len(X),bool); mask[va]=False
    T=Y[va,0]
    # 1) CatBoost MAE iron (3 seeds)
    cb=[]
    for sd in (7,17,27):
        m=CatBoostRegressor(loss_function="MAE",iterations=1200,learning_rate=0.05,depth=7,l2_leaf_reg=2.0,verbose=0,thread_count=4,random_seed=sd,allow_writing_files=False)
        m.fit(X[mask],Y[mask,0]); cb.append(m.predict(X[va]))
    cb=np.stack(cb); np.save(str(OUT/("cb_%s.npy"%f)),cb)
    # 2) TabPFN iron
    t0=time.time()
    m=TabPFNRegressor(model_path=CK, device="cpu", ignore_pretraining_limits=True, random_state=0, show_progress_bar=False)
    m.fit(X[mask],Y[mask,0]); tp=np.asarray(m.predict(X[va],output_type="median"),float).ravel()
    np.save(str(OUT/("tp_%s.npy"%f)),tp)
    cbm=float(np.abs(cb.mean(0)-T).mean()); cbb=float(np.abs(cb[0]-T).mean()); tpm=float(np.abs(tp-T).mean())
    best=(9e9,None)
    for w in np.arange(0,0.51,0.05):
        v_=float(np.abs((1-w)*cb.mean(0)+w*tp-T).mean())
        if v_<best[0]: best=(v_,round(w,2))
    res[f]={"champ":CM[f],"cb1":cbb,"cb3":cbm,"tabpfn":tpm,"blend":best[0],"w":best[1]}
    print("  %s: champion %.3f | CatBoost(1seed) %.3f | CatBoost(3seed pool) %.3f | TabPFN %.3f | blend %.3f @w=%.2f  [%.0fs]"%(
        f,CM[f],cbb,cbm,tpm,best[0],best[1],time.time()-t0),flush=True)
print("\nMEAN: champion %.4f | CB3 池 %.4f | TabPFN %.4f | blend %.4f"%(
    np.mean([res[f]["champ"] for f in FL]),np.mean([res[f]["cb3"] for f in FL]),
    np.mean([res[f]["tabpfn"] for f in FL]),np.mean([res[f]["blend"] for f in FL])),flush=True)
json.dump(res,open(OUT/"iron_results.json","w"),indent=1)
print("DONE",flush=True)
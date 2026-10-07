import sys, os, json, glob, time, importlib.util
os.environ.setdefault("OMP_NUM_THREADS","6")
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code"); OUT=Z/"research"/"iron5"
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc", CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
FOLDS={f:np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
       for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
                     ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
                     ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json"))}
from tabpfn import TabPFNRegressor
from catboost import CatBoostRegressor
CK=str(Z/"models"/"tabpfn-v2.5-regressor-v2.5_low-skew.ckpt")
oof={f:[] for f in FOLDS}
for d in ("cfgpool","rndpool","xpool","newpool2","newpool4"):
    for q in sorted(glob.glob(str(Z/"research"/d/"pool"/"*.npz"))):
        bn=os.path.basename(q)
        if "__" not in bn: continue
        tag,seed=bn.split("__")[0],bn.split("__")[1]
        v={}; ok=True
        for f in FOLDS:
            w=os.path.join(os.path.dirname(q),"%s__%s__%s.npz"%(tag,seed,f))
            if not os.path.exists(w): ok=False; break
            a=np.load(w)["time"]
            if len(a)!=len(FOLDS[f]): ok=False; break
            v[f]=a
        if ok:
            for f in v: oof[f].append(v[f])
POOL_T={f:np.mean(np.stack(oof[f]),0) for f in FOLDS}
for f in FOLDS:
    out=OUT/("xpool_%s.npy"%f)
    va=FOLDS[f]; m=np.ones(len(X),bool); m[va]=False
    cb=CatBoostRegressor(loss_function="MAE",iterations=1200,learning_rate=0.05,depth=7,l2_leaf_reg=2.0,verbose=0,thread_count=6,random_seed=7,allow_writing_files=False)
    cb.fit(X[m],Y[m,1]); that=cb.predict(X); feat=that.copy(); feat[va]=POOL_T[f]
    XX=np.hstack([X,feat[:,None]])
    mm=TabPFNRegressor(model_path=CK, device="cpu", ignore_pretraining_limits=True, random_state=0, show_progress_bar=False)
    mm.fit(XX[m],Y[m,0]); p=np.asarray(mm.predict(XX[va]),float).ravel()
    np.save(str(out),p); print("xpool-time-iron %s MAE %.4f"%(f,float(np.abs(p-Y[va,0]).mean())),flush=True)
print("DONE_B",flush=True)
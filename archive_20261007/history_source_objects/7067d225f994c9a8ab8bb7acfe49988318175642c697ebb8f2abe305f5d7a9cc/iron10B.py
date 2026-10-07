import sys, os, json, time, importlib.util
os.environ.setdefault("OMP_NUM_THREADS","8")
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code"); OUT=Z/"research"/"iron10"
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
import lightgbm as lgb
CK=r"Z:\models\tabpfn-v2.5-regressor-v2.5_low-skew.ckpt"
for f in FOLDS:
    va=FOLDS[f]; m=np.ones(len(X),bool); m[va]=False
    idx=np.where(m)[0]; rs=np.random.RandomState(0); perm=rs.permutation(len(idx)); h=len(idx)//2
    A,B=idx[perm[:h]],idx[perm[h:]]
    # OOF residuals inside the training set (2-fold)
    res=np.zeros(len(idx))
    for tr_i,va_i in ((A,B),(B,A)):
        mm=TabPFNRegressor(model_path=CK, device="cpu", ignore_pretraining_limits=True, random_state=0, show_progress_bar=False)
        mm.fit(X[tr_i],Y[tr_i,0]); pr=np.asarray(mm.predict(X[va_i]),float).ravel()
        pos={v:k for k,v in enumerate(idx)}
        for k,ri in enumerate(va_i): res[pos[ri]]=Y[ri,0]-pr[k]
    rm=lgb.LGBMRegressor(objective="regression_l1",n_estimators=400,learning_rate=0.03,num_leaves=31,min_child_samples=20,n_jobs=8,random_state=7,verbose=-1)
    rm.fit(X[idx],res)
    mm=TabPFNRegressor(model_path=CK, device="cpu", ignore_pretraining_limits=True, random_state=0, show_progress_bar=False)
    mm.fit(X[m],Y[m,0]); base=np.asarray(mm.predict(X[va]),float).ravel()
    corr=rm.predict(X[va])
    best=None
    for w in (0.0,0.2,0.3,0.5,0.7,1.0):
        v=float(np.abs(base+w*corr-Y[va,0]).mean())
        if best is None or v<best[0]: best=(v,w)
    np.save(str(OUT/("resid_%s.npy"%f)),base+best[1]*corr)
    print("RESID iron %s base %.4f -> corrected %.4f (w=%.1f) [delta %+.4f]"%(f,float(np.abs(base-Y[va,0]).mean()),best[0],best[1],best[0]-float(np.abs(base-Y[va,0]).mean())),flush=True)
print("DONE_B",flush=True)
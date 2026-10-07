"""Does the cross-target (time) feature push TabPFN low-skew IRON below the champion (dev1=20.086)?"""
import sys, os, json, time, importlib.util
os.environ.setdefault("OMP_NUM_THREADS","4")
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code"); OUT=Z/"research"/"xiron"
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
from catboost import CatBoostRegressor
from tabpfn import TabPFNRegressor
for f in ("dev1","dev0"):
    va=FOLDS[f]; mask=np.ones(len(X),bool); mask[va]=False
    # stage-1: time model on fold-train -> prediction for ALL rows (no valid labels used)
    m1=CatBoostRegressor(loss_function="MAE",iterations=1200,learning_rate=0.05,depth=7,l2_leaf_reg=2.0,verbose=0,thread_count=4,random_seed=7,allow_writing_files=False)
    m1.fit(X[mask],Y[mask,1]); that=m1.predict(X)
    XX=np.hstack([X,that[:,None]])
    t0=time.time()
    m=TabPFNRegressor(model_path=r"Z:\models\tabpfn-v2.5-regressor-v2.5_low-skew.ckpt", device="cpu", ignore_pretraining_limits=True, random_state=0, show_progress_bar=False)
    m.fit(XX[mask],Y[mask,0]); p=np.asarray(m.predict(XX[va],output_type="median"),float).ravel()
    np.save(str(OUT/("lowskew_plus_time_%s.npy"%f)), p)
    mae=float(np.abs(p-Y[va,0]).mean())
    CH=np.load(str(Z/"repro_repo"/("work/agent_dream_20260927_v4/evidence/r19b/%s/MATCHED.npz"%f)))["baseline"][:,0] if f!="dev2" else np.load(str(Z/"repro_repo"/"work/structural_dream_20260927_r11_logsmooth/runs/dev2/champion_development_reference.npz"))["pred"][:,0]
    print("%s: TabPFN-lowskew+时间特征 iron MAE %.4f | 冠军 %.4f | 差 %+.4f  [%.0fs]"%(
        f,mae,float(np.abs(CH-Y[va,0]).mean()),mae-float(np.abs(CH-Y[va,0]).mean()),time.time()-t0),flush=True)
    # blend with champion
    best=(9e9,None)
    for w in np.arange(0,0.65,0.05):
        v=float(np.abs((1-w)*CH+w*p-Y[va,0]).mean())
        if v<best[0]: best=(v,round(w,2))
    print("   冠军 + w*该模型 最优 %.4f @w=%.2f (冠军 %.4f, %+.4f)"%(best[0],best[1],float(np.abs(CH-Y[va,0]).mean()),best[0]-float(np.abs(CH-Y[va,0]).mean())),flush=True)
print("DONE",flush=True)
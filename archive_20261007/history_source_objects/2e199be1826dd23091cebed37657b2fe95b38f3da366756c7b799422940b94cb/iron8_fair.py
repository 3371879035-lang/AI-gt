"""CORRECTED evaluation: iron model with the feature the DEPLOYMENT actually uses
(single CatBoost time model trained on fold-train), not the strong pool OOF column."""
import sys, os, json, time, importlib.util
os.environ.setdefault("OMP_NUM_THREADS","8")
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code"); OUT=Z/"research"/"iron8"
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc", CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
FOLDS={f:np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
       for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
                     ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
                     ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json"))}
from catboost import CatBoostRegressor
from tabpfn import TabPFNRegressor
for f in FOLDS:
    out=OUT/("iron_fair_%s.npy"%f)
    va=FOLDS[f]; m=np.ones(len(X),bool); m[va]=False
    cb=CatBoostRegressor(loss_function="MAE",iterations=1200,learning_rate=0.05,depth=7,l2_leaf_reg=2.0,verbose=0,thread_count=8,random_seed=7,allow_writing_files=False)
    cb.fit(X[m],Y[m,1]); feat=cb.predict(X)          # <-- 与部署一致：单模型时长预测
    XX=np.hstack([X,feat[:,None]])
    t0=time.time()
    mm=TabPFNRegressor(model_path=r"Z:\models\tabpfn-v2.5-regressor-v2.5_low-skew.ckpt", device="cpu", ignore_pretraining_limits=True, random_state=0, show_progress_bar=False)
    mm.fit(XX[m],Y[m,0]); p=np.asarray(mm.predict(XX[va]),float).ravel()
    np.save(str(out),p)
    print("FAIR iron %s MAE %.4f  (有池特征版 %.4f | 无特征版 %.4f) [%.0fs]"%(
        f,float(np.abs(p-Y[va,0]).mean()),
        float(np.abs(np.load(str(Z/"research"/"iron5"/("xpool_%s.npy"%f)))-Y[va,0]).mean()),
        float(np.abs(np.load(str(Z/"research"/"iron3"/("iron_lowskew_%s.npy"%f)))-Y[va,0]).mean()), time.time()-t0),flush=True)
print("DONE",flush=True)
"""Two-stage cross-target features (dev1 signal test):
stage1: train target B on fold-train -> predict ALL 2754 rows -> use as a feature for target A."""
import sys, os, json, importlib.util, time
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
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
CH={}
for f in ("dev0","dev1","dev2"):
    pp=(Z/"repro_repo"/"work/structural_dream_20260927_r11_logsmooth/runs/dev2/champion_development_reference.npz") if f=="dev2" \
       else (Z/"repro_repo"/("work/agent_dream_20260927_v4/evidence/r19b/%s/MATCHED.npz"%f))
    with np.load(pp) as z: CH[f]=(z["pred"] if f=="dev2" else z["baseline"])[:,0]
from catboost import CatBoostRegressor
def cb(target):
    return CatBoostRegressor(loss_function="MAE",iterations=1200,learning_rate=0.05,depth=7,l2_leaf_reg=2.0,verbose=0,thread_count=4,random_seed=7,allow_writing_files=False)
f="dev1"; va=FOLDS[f]; mask=np.ones(len(X),bool); mask[va]=False
print("champion iron dev1 = 20.086",flush=True)
# baseline
m=cb(0); m.fit(X[mask],Y[mask,0]); p0=m.predict(X[va]); print("  基线 CB iron            %.4f"%float(np.abs(p0-Y[va,0]).mean()),flush=True)
# stage1: time model trained on fold-train
t0=time.time(); m1=cb(1); m1.fit(X[mask],Y[mask,1]); that=m1.predict(X)
print("  stage1 时间模型（含全行预测）完成 %.0fs，其 dev1 MAE %.4f"%(time.time()-t0,float(np.abs(that[va]-Y[va,1]).mean())),flush=True)
m2=cb(0); m2.fit(np.hstack([X,that[:,None]])[mask],Y[mask,0]); p2=m2.predict(np.hstack([X,that[:,None]])[va])
print("  + 跨目标特征（时间预测）  %.4f  (%+.4f)"%(float(np.abs(p2-Y[va,0]).mean()),float(np.abs(p2-Y[va,0]).mean()-np.abs(p0-Y[va,0]).mean())),flush=True)
# 反向：iron 预测当 time 特征
m3=cb(0); m3.fit(X[mask],Y[mask,0]); ihat=m3.predict(X)
q0=cb(1); q0.fit(X[mask],Y[mask,1]); b0=q0.predict(X[va])
q1=cb(1); q1.fit(np.hstack([X,ihat[:,None]])[mask],Y[mask,1]); b1=q1.predict(np.hstack([X,ihat[:,None]])[va])
print("  time 基线 %.4f -> +铁列预测特征 %.4f (%+.4f)"%(float(np.abs(b0-Y[va,1]).mean()),float(np.abs(b1-Y[va,1]).mean()),float(np.abs(b1-Y[va,1]).mean()-np.abs(b0-Y[va,1]).mean())),flush=True)
print("DONE",flush=True)
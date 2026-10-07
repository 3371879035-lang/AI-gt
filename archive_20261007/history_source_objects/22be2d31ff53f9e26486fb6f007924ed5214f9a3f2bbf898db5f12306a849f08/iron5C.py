import sys, os, json, importlib.util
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
CK=str(Z/"models"/"tabpfn-v2.5-regressor-v2.5_low-skew.ckpt")
for sd in (1,2):
    for f in FOLDS:
        out=OUT/("log_s%d_%s.npy"%(sd,f))
        if out.exists(): continue
        va=FOLDS[f]; m=np.ones(len(X),bool); m[va]=False
        mm=TabPFNRegressor(model_path=CK, device="cpu", ignore_pretraining_limits=True, random_state=sd, show_progress_bar=False)
        mm.fit(X[m],np.log(Y[m,0])); p=np.exp(np.asarray(mm.predict(X[va]),float).ravel())
        np.save(str(out),p); print("log seed%d %s MAE %.4f"%(sd,f,float(np.abs(p-Y[va,0]).mean())),flush=True)
print("DONE_C",flush=True)
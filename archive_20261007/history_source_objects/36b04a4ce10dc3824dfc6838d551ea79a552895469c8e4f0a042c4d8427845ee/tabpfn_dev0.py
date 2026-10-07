import sys, os, json, time, importlib.util
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="3"
from pathlib import Path
import numpy as np
import torch; torch.set_num_threads(3)
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
name,ckpt=sys.argv[1],sys.argv[2]
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc",CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
folds={f:np.asarray(json.loads((Z/"repro_repo"/s).read_text(encoding="utf-8"))["fold"]["valid"])
       for f,s in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
                   ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
                   ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json"))}
OUT=Z/"research"/"tabpfn"
from tabpfn import TabPFNRegressor
for f in ("dev0",):
    out=OUT/("%s_%s.npy"%(name,f))
    if out.exists(): print("exists",out.name,flush=True); continue
    va=folds[f]; m=np.ones(len(X),bool); m[va]=False; t0=time.time()
    mm=TabPFNRegressor(model_path=ckpt,device="cpu",ignore_pretraining_limits=True,random_state=0,show_progress_bar=False)
    mm.fit(X[m],Y[m,1]); p=np.asarray(mm.predict(X[va],output_type="median"),float).ravel()
    np.save(str(out),p)
    print("%s %s done MAE %.4f [%.0fs]"%(name,f,float(np.abs(p-Y[va,1]).mean()),time.time()-t0),flush=True)
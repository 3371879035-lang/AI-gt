"""IRON: build the best DEPLOYABLE iron column in absolute terms.
TabPFN variants x folds + log-target + multi-seed bagging. No champion comparison."""
import sys, os, json, time, importlib.util
os.environ.setdefault("OMP_NUM_THREADS","6")
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code"); OUT=Z/"research"/"iron4"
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
from tabpfn import TabPFNRegressor
MODELS={"lowskew":"tabpfn-v2.5-regressor-v2.5_low-skew.ckpt","small":"tabpfn-v2.5-regressor-v2.5_small-samples.ckpt",
        "quant":"tabpfn-v2.5-regressor-v2.5_quantiles.ckpt","v35":"tabpfn-v3.5-20260909.safetensors"}
which=sys.argv[1] if len(sys.argv)>1 else "small_quant_v35"
folds=sys.argv[2].split(",") if len(sys.argv)>2 else ["dev0","dev2"]
for nm in which.split("_"):
    ck=str(Z/"models"/MODELS[nm])
    for f in folds:
        out=OUT/("iron_%s_%s.npy"%(nm,f))
        if out.exists(): print("reuse",nm,f,flush=True); continue
        va=FOLDS[f]; mask=np.ones(len(X),bool); mask[va]=False
        t0=time.time()
        m=TabPFNRegressor(model_path=ck, device="cpu", ignore_pretraining_limits=True, random_state=0, show_progress_bar=False)
        m.fit(X[mask],Y[mask,0]); p=np.asarray(m.predict(X[va],output_type="median"),float).ravel()
        np.save(str(out),p)
        print("%-8s %s iron MAE %.4f [%.0fs]"%(nm,f,float(np.abs(p-Y[va,0]).mean()),time.time()-t0),flush=True)
print("DONE",which,folds,flush=True)
import sys, os, json, time, importlib.util
os.environ.setdefault("OMP_NUM_THREADS","8")
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code"); OUT=Z/"research"/"iron10"
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc", CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
Y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
FOLDS={f:np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
       for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
                     ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
                     ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json"))}
PHYS=[c for c in ["pig","all_quality","consumption","fuel_rate","coke_rate","coal_rate","hot_air_temp","furnace_throat_temp","spout_no"] if c in tr.columns]
print("physics features:",PHYS,flush=True)
X=tr[PHYS].to_numpy(float)
from tabpfn import TabPFNRegressor
for f in FOLDS:
    va=FOLDS[f]; m=np.ones(len(X),bool); m[va]=False
    t0=time.time()
    mm=TabPFNRegressor(model_path=r"Z:\models\tabpfn-v2.5-regressor-v2.5_low-skew.ckpt", device="cpu", ignore_pretraining_limits=True, random_state=0, show_progress_bar=False)
    mm.fit(X[m],Y[m,0]); p=np.asarray(mm.predict(X[va]),float).ravel()
    np.save(str(OUT/("phys_%s.npy"%f)),p)
    print("PHYS iron %s MAE %.4f  (全特征 %.4f) [%.0fs]"%(f,float(np.abs(p-Y[va,0]).mean()),
        float(np.abs(np.load(str(Z/"research"/"iron3"/("iron_lowskew_%s.npy"%f)))-Y[va,0]).mean()),time.time()-t0),flush=True)
print("DONE_A",flush=True)
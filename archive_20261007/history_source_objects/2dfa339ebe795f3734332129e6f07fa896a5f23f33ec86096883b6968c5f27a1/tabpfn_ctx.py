"""TabPFN in its DESIGNED regime: small context. Sub-sample the training set (256/512/1024 rows)
and see whether standalone accuracy changes (dev1/dev2)."""
import sys, os, json, glob, time, importlib.util
os.environ.setdefault("OMP_NUM_THREADS","4")
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code"); OUT=Z/"research"/"tabpfn"
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc", CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
folds={}
for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
              ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
              ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    folds[f]=np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
from tabpfn import TabPFNRegressor
CK=r"Z:\models\tabpfn-v2.5-regressor-v2.5_default.ckpt"
for f in ("dev1","dev2"):
    va=folds[f]; mask=np.ones(len(X),bool); mask[va]=False
    pool=np.where(mask)[0]
    for n in (256,512,1024):
        rs=np.random.RandomState(0); sel=rs.permutation(pool)[:n]
        t0=time.time()
        m=TabPFNRegressor(model_path=CK, device="cpu", ignore_pretraining_limits=False, random_state=0, show_progress_bar=False)
        m.fit(X[sel],Y[sel,1]); p=np.asarray(m.predict(X[va],output_type="median"),float).ravel()
        print("ctx=%4d %s mae %.4f [%.0fs]"%(n,f,float(np.abs(p-Y[va,1]).mean()),time.time()-t0),flush=True)
        np.save(str(OUT/("tabpfn_ctx%d_%s.npy"%(n,f))), p)
print("DONE",flush=True)
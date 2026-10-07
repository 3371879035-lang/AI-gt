import sys, os, json, importlib.util, time
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="2"
from pathlib import Path
import numpy as np
Z=Path("Z:/"); KIT=Z/"REPRO_KIT_POOL141"; OUT=Path(r"Z:\REPRO_RUN40_FRESH"); OUT.mkdir(parents=True,exist_ok=True)
CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
D=load("dx",KIT/"code"/"distribution_x.py"); core=load("dioc",CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data"); te=core.read_test(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float); XE=te[core.ALL_FEATURES].to_numpy(float)
cfg=dict(json.loads((KIT/"code"/"recipe.json").read_text(encoding="utf-8"))); cfg["inner_fraction"]=0.3
sh,ns=int(sys.argv[1]),int(sys.argv[2])
for s in [500001+i for i in range(40)][sh::ns]:
    out=OUT/("t_%d.npy"%s)
    if out.exists(): continue
    t0=time.time(); p,_=D.fit_predict(cfg,X,Y,XE,seed=s,feature_names=core.ALL_FEATURES)
    np.save(str(out), np.asarray(p[:,1],float)); print("seed %d %.0fs"%(s,time.time()-t0),flush=True)
print("shard %d done"%sh,flush=True)
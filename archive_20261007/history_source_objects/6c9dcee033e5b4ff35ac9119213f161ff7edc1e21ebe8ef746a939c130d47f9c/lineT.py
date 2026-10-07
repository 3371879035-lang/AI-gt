"""Line T: 扩充自研池（c8/o1 风格新 seed），评估池均值/official-formula 分的边际变化。"""
import sys, os, json, importlib.util, time
os.environ.setdefault("OMP_NUM_THREADS","8")
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code"); OUT=Z/"research"/"poolT"
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
D=load("dx", Z/"research"/"REPRO_KIT_POOL141"/"code"/"distribution_x.py") if (Z/"research"/"REPRO_KIT_POOL141"/"code"/"distribution_x.py").exists() else load("dx", Z/"driver"/"distribution_x.py")
core=load("dioc", CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data"); te=core.read_test(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float); XE=te[core.ALL_FEATURES].to_numpy(float)
KIT=Z/"REPRO_KIT_POOL141"; base=json.loads((KIT/"code"/"recipe.json").read_text(encoding="utf-8"))
# c8 风格（inner_fraction=0.3）
cfg=dict(base); cfg["inner_fraction"]=0.3
sh,nsh=int(sys.argv[1]),int(sys.argv[2])
for s in range(500001+sh, 500041, nsh):
    out=OUT/("t_%d.npy"%s)
    if out.exists(): continue
    t0=time.time(); p,_=D.fit_predict(cfg,X,Y,XE,seed=s,feature_names=core.ALL_FEATURES)
    np.save(str(out), np.asarray(p[:,1],float)); print("seed %d done %.0fs"%(s,time.time()-t0),flush=True)
print("T shard %d done"%sh,flush=True)
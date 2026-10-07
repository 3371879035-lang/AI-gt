"""为 Line T 的 40 个新 seed 补跑三折预测（本地评估用）。"""
import sys, os, json, importlib.util, time
os.environ.setdefault("OMP_NUM_THREADS","8")
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code"); OUT=Z/"research"/"poolT_folds"
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
D=load("dx", Z/"RESEARCH"/".."/"x") if False else None
KIT=Z/"REPRO_KIT_POOL141"
D=load("dx", KIT/"code"/"distribution_x.py"); core=load("dioc", CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
FOLDS={}
for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
              ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
              ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    FOLDS[f]=np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
base=json.loads((KIT/"code"/"recipe.json").read_text(encoding="utf-8")); cfg=dict(base); cfg["inner_fraction"]=0.3
sh,nsh=int(sys.argv[1]),int(sys.argv[2])
seeds=[500001+i for i in range(40)][sh::nsh]
for s in seeds:
    for f in FOLDS:
        out=OUT/("t_%d__%s.npz"%(s,f))
        if out.exists(): continue
        va=FOLDS[f]; m=np.ones(len(X),bool); m[va]=False
        t0=time.time()
        p,_=D.fit_predict(cfg,X[m],Y[m],X[va],seed=s,feature_names=core.ALL_FEATURES)
        np.savez_compressed(str(out), time=np.asarray(p[:,1],float))
        print("seed %d %s done %.0fs"%(s,f,time.time()-t0),flush=True)
print("T-fold shard %d done"%sh,flush=True)
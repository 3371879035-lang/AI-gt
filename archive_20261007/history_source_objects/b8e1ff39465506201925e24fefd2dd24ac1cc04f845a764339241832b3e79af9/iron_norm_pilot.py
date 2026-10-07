import sys, os, json, importlib.util, time
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="2"
from pathlib import Path
import numpy as np
Z=Path("Z:/"); KIT=Z/"REPRO_KIT_POOL141"; CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
D=load("dx",KIT/"code"/"distribution_x.py"); core=load("dioc",CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
F={f:np.asarray(json.loads((Z/"repro_repo"/s).read_text(encoding="utf-8"))["fold"]["valid"])
   for f,s in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
               ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
               ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json"))}
BASE=json.loads((KIT/"code"/"recipe.json").read_text(encoding="utf-8"))
MU=float(Y[:,0].mean()); SD=float(Y[:,0].std())
print("iron mean %.2f std %.2f"%(MU,SD),flush=True)
WIDE=[{"width":256,"depth":3},{"width":512,"depth":3},{"width":256,"depth":4,"backbone":"mlp"},{"width":128,"depth":3}]
loc,scale=({} if False else MU),SD
for i,var in enumerate(WIDE):
    cfg=dict(BASE); cfg.update(var); cfg["target_scope"]="iron"
    if cfg.get("backbone")=="mlp":
        cfg["input_features"]=core.ALL_FEATURES; cfg["pair_names"]=None; cfg["interaction_kind"]="product"
    va=F["dev0"]; m=np.ones(len(X),bool); m[va]=False
    Yn=np.c_[ (Y[:,0]-MU)/SD, Y[:,1] ]
    t0=time.time()
    p,_=D.fit_predict(cfg,X[m],Yn[m],X[va],seed=900001+i,feature_names=core.ALL_FEATURES)
    pr=np.asarray(p[:,0],float)*SD+MU
    y=Y[va,0]
    print("cfg %-42s MAE %.3f  WMAPE %.5f  [%.0fs]"%(str(var),float(np.abs(pr-y).mean()),float(np.abs(pr-y).sum()/np.abs(y).sum()),time.time()-t0),flush=True)
print("done")
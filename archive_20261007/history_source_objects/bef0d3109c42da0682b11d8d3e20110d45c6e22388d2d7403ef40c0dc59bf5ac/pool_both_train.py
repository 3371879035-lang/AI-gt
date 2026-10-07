"""Retrain the 181 experts saving BOTH columns (iron + time) for iron-pool evaluation."""
import sys, os, json, importlib.util, time
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="2"
from pathlib import Path
import numpy as np
Z=Path("Z:/"); KIT=Z/"REPRO_KIT_POOL141"; OUT=Z/"research"/"pool_iron"; OUT.mkdir(parents=True,exist_ok=True)
CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
D=load("dx",KIT/"code"/"distribution_x.py"); core=load("dioc",CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data"); te=core.read_test(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float); XE=te[core.ALL_FEATURES].to_numpy(float)
CFGm={}; exec(compile((KIT/"code"/"train_cfg.py").read_text(encoding="utf-8"),"tcfg","exec"), CFGm)
Xm={}; exec(compile((KIT/"code"/"train_x.py").read_text(encoding="utf-8"),"tx","exec"), Xm)
keys=json.loads((KIT/"inputs"/"expert_keys.json").read_text(encoding="utf-8"))
jobs=[("k",f,t,s,None) for f,t,s in keys]+[("n",None,None,s,1) for s in range(500001,500041)]
sh,ns=int(sys.argv[1]),int(sys.argv[2])
for kind,fam,tag,seed,_ in jobs[sh::ns]:
    out=OUT/("%s_%s_%s_%s.npz"%(kind,fam or "new",tag or "c8",seed))
    if out.exists(): continue
    if kind=="k":
        base=dict(CFGm["BASE"]) if fam=="cfgpool" else dict(Xm["BASE"])
        cfg=base; cfg.update((CFGm["CFG"] if fam=="cfgpool" else Xm["VAR"])[tag])
    else:
        cfg=dict(json.loads((KIT/"code"/"recipe.json").read_text(encoding="utf-8"))); cfg["inner_fraction"]=0.3
    t0=time.time(); p,_=D.fit_predict(cfg,X,Y,XE,seed=int(seed),feature_names=core.ALL_FEATURES)
    np.savez_compressed(str(out), iron=np.asarray(p[:,0],float), time=np.asarray(p[:,1],float))
    print("%s %s %s [%.0fs]"%(kind,fam,tag if tag else seed,time.time()-t0),flush=True)
print("shard %d done"%sh,flush=True)
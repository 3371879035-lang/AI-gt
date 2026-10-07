"""Fold-wise retrain of the 181 experts saving BOTH columns -> for iron-pool + time-pool evaluation on the E235 yardstick."""
import sys, os, json, importlib.util, time
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="2"
from pathlib import Path
import numpy as np
Z=Path("Z:/"); KIT=Z/"REPRO_KIT_POOL141"; OUT=Path(os.environ.get("FOLD_OUT", str(Z/"research"/"pool_iron_folds"))); OUT.mkdir(parents=True,exist_ok=True)
CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
D=load("dx",KIT/"code"/"distribution_x.py"); core=load("dioc",CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
FOLDS={f:np.asarray(json.loads((Z/"repro_repo"/s).read_text(encoding="utf-8"))["fold"]["valid"])
       for f,s in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
                   ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
                   ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json"))}
CFGm={}; exec(compile((KIT/"code"/"train_cfg.py").read_text(encoding="utf-8"),"tcfg","exec"), CFGm)
Xm={}; exec(compile((KIT/"code"/"train_x.py").read_text(encoding="utf-8"),"tx","exec"), Xm)
keys=json.loads((KIT/"inputs"/"expert_keys.json").read_text(encoding="utf-8"))
NMAX=int(os.environ.get("NMAX","0")) or None
jobs=[("k",f,t,s) for f,t,s in keys]+[("n","new","c8",s) for s in range(500001,500041)]
if NMAX: jobs=jobs[:NMAX]
sh,ns=int(sys.argv[1]),int(sys.argv[2])
for kind,fam,tag,seed in jobs[sh::ns]:
    if kind=="k":
        base=dict(CFGm["BASE"]) if fam=="cfgpool" else dict(Xm["BASE"])
        cfg=base; cfg.update((CFGm["CFG"] if fam=="cfgpool" else Xm["VAR"])[tag])
    else:
        cfg=dict(json.loads((KIT/"code"/"recipe.json").read_text(encoding="utf-8"))); cfg["inner_fraction"]=0.3
    for f in ("dev0","dev1","dev2"):
        out=OUT/("%s_%s_%s_%s__%s.npz"%(kind,fam,tag,seed,f))
        if out.exists(): continue
        va=FOLDS[f]; m=np.ones(len(X),bool); m[va]=False
        t0=time.time(); p,_=D.fit_predict(cfg,X[m],Y[m],X[va],seed=int(seed),feature_names=core.ALL_FEATURES)
        np.savez_compressed(str(out), iron=np.asarray(p[:,0],float), time=np.asarray(p[:,1],float))
        print("%s %s %s %s [%.0fs]"%(kind,fam,tag,f,time.time()-t0),flush=True)
print("shard %d done"%sh,flush=True)
"""Self-training (pseudo-label) experiment, fold-wise honest:
for fold f: fit on other folds -> pseudo-label the 322 test rows -> refit on (other folds + pseudo test) -> predict fold f."""
import sys, os, json, importlib.util, time
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="2"
from pathlib import Path
import numpy as np
Z=Path("Z:/"); KIT=Z/"REPRO_KIT_POOL141"; ART=Path(r"D:\AI+钢铁2\research\20261002_until22\artifacts")
CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
OUT=Z/"research"/"pseudo"; OUT.mkdir(parents=True,exist_ok=True)
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
D=load("dx",KIT/"code"/"distribution_x.py"); core=load("dioc",CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data"); te=core.read_test(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
XE=te[core.ALL_FEATURES].to_numpy(float)
FL=("dev0","dev1","dev2")
F={f:np.asarray(json.loads((Z/"repro_repo"/s).read_text(encoding="utf-8"))["fold"]["valid"])
   for f,s in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
               ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
               ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json"))}
def wmf(p,y): return float(np.abs(p-y).sum()/np.abs(y).sum())
sh,ns=int(sys.argv[1]),int(sys.argv[2])
CFGS=[("time_add",{"target_scope":"time"}),("time_mlp",{"target_scope":"time","backbone":"mlp"}),
      ("iron_mlp",{"target_scope":"iron","backbone":"mlp","width":256,"depth":3})]
for ci,(nm,ov) in enumerate(CFGS[sh::ns]):
    cfg0=dict(json.loads((KIT/"code"/"recipe.json").read_text(encoding="utf-8"))); cfg0.update(ov)
    if cfg0.get("backbone")=="mlp":
        cfg0["input_features"]=list(core.ALL_FEATURES); cfg0["pair_names"]=None; cfg0["interaction_kind"]="product"
    for f in FL:
        out=OUT/("%s__%s.npz"%(nm,f))
        if out.exists(): continue
        idx=np.concatenate([F[g] for g in FL if g!=f]); va=F[f]
        yv=Y[va]; t0=time.time()
        # stage 1: base model
        p1,_=D.fit_predict(cfg0,X[idx],Y[idx],X[va],seed=930001,feature_names=core.ALL_FEATURES)
        pe,_=D.fit_predict(cfg0,X[idx],Y[idx],XE,seed=930001,feature_names=core.ALL_FEATURES)
        # stage 2: refit with pseudo-labelled test rows (weight by replication x2)
        Xa=np.vstack([X[idx],XE,XE]); Ya=np.vstack([Y[idx],np.asarray(pe,float),np.asarray(pe,float)])
        p2,_=D.fit_predict(cfg0,Xa,Ya,X[va],seed=930002,feature_names=core.ALL_FEATURES)
        p1=np.asarray(p1,float); p2=np.asarray(p2,float)
        np.savez_compressed(str(out), p1=p1, p2=p2, y=yv)
        print("%-9s %s stage1 iron %.4f time %.4f | stage2 iron %.4f time %.4f [%.0fs]"%(nm,f,
            float(np.abs(p1[:,0]-yv[:,0]).mean()),float(np.abs(p1[:,1]-yv[:,1]).mean()),
            float(np.abs(p2[:,0]-yv[:,0]).mean()),float(np.abs(p2[:,1]-yv[:,1]).mean()),time.time()-t0),flush=True)
print("shard %d done"%sh,flush=True)
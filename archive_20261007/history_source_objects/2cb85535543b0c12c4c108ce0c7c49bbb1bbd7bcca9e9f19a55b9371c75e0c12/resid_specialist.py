"""Residual specialists: target = truth_time - E235_time (OOF per row from the E235 fold models).
LOO protocol: train on 2 folds' rows, predict the held-out fold; then blend E235 + alpha*pred."""
import sys, os, json, importlib.util, time
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="2"
from pathlib import Path
import numpy as np
Z=Path("Z:/"); ART=Path(r"D:\AI+钢铁2\research\20261002_until22\artifacts"); KIT=Z/"REPRO_KIT_POOL141"
CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
OUT=Z/"research"/"resid_spec"; OUT.mkdir(parents=True,exist_ok=True)
sh,ns=int(sys.argv[1]),int(sys.argv[2])
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
D=load("dx",KIT/"code"/"distribution_x.py"); core=load("dioc",CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
FOLDS={f:np.asarray(json.loads((Z/"repro_repo"/s).read_text(encoding="utf-8"))["fold"]["valid"])
       for f,s in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
                   ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
                   ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json"))}
FL=("dev0","dev1","dev2")
EP={}; RES={}
for f in FL:
    with np.load(str(ART/("E235_WarmExpertSharpness__%s"%f)/"predictions.npz")) as z:
        va=z["valid_idx"]; EP[f]=z["pred"][:,1].copy(); RES[f]=z["truth"][:,1]-EP[f]
cfg=dict(json.loads((KIT/"code"/"recipe.json").read_text(encoding="utf-8"))); cfg["inner_fraction"]=0.3
seeds=[700000+1+i for i in range(12)][sh::ns]
t0=time.time()
for s in seeds:
    out=OUT/("r_%d.npz"%s)
    if out.exists(): continue
    preds={}; maes={}
    for f in FL:
        others=[g for g in FL if g!=f]
        idx=np.concatenate([FOLDS[g] for g in others]); tgt=np.concatenate([RES[g] for g in others])
        Ys=np.c_[Y[idx,0], tgt+1000.0]
        p,_=D.fit_predict(cfg,X[idx],Ys,X[FOLDS[f]],seed=s,feature_names=core.ALL_FEATURES)
        pr=np.asarray(p[:,1],float)-1000.0
        preds[f]=pr
        y=RES[f]; maes[f]=float(np.abs(pr-y).mean())
    corr={f:float(np.corrcoef(preds[f],RES[f])[0,1]) for f in FL}
    np.savez_compressed(str(out),**{("pred_%s"%f):preds[f] for f in FL},corr=np.array([corr[f] for f in FL]))
    print("seed %d MAE_res %s corr %s [%.0fs]"%(s,{k:round(v,3) for k,v in maes.items()},{k:round(v,3) for k,v in corr.items()},time.time()-t0),flush=True)
print("shard %d done"%sh,flush=True)
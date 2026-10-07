"""CLEAN holdout (v7): train top-3 v7 genomes + 2 controls on DEV only; score on the 689 HOLD rows.
The whole v7 search never trained on HOLD (strict isolation), so this is a genuine end-to-end holdout."""
import os, sys, json, time, importlib.util
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
DATA=Z/"repro_repo"/"work/v20y_final_20260926"/"data"
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
D=load("distc", Z/"driver"/"distribution_x.py"); core=load("dioc", CODE/"data_io.py")
tr=core.read_train(DATA); x=tr[core.ALL_FEATURES].to_numpy(float); y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
FEATS=list(core.ALL_FEATURES); BASE=json.loads((CODE/"recipe.json").read_text(encoding="utf-8"))
folds={}
for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
              ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
              ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    folds[f]=np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
COVER=np.zeros(len(x),bool)
for f in folds: COVER[folds[f]]=True
DEV=np.where(COVER)[0]; HOLD=np.where(~COVER)[0]
recs=[json.loads(l) for l in (Z/"research"/"dream_rsi_v7"/"ledger.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
good=sorted([r for r in recs if r.get("status")=="ok"],key=lambda r:float(r["reward"]))
picks=good[:3]
ctrl=[r for r in recs if r["op"].startswith("seed")][:2]
print("v7 records=%d | holdout rows=%d | picks=%d"%(len(recs),len(HOLD),len(picks)),flush=True)
def score(g,label):
    t0=time.time(); pr,_=D.fit_predict(g,x[DEV],y[DEV],x[HOLD],seed=340001,feature_names=FEATS)
    m=float(np.abs(np.asarray(pr[:,1],float)-y[HOLD,1]).mean())
    print("  %-16s HOLD MAE %.4f (%.0fs) [dev-fold reward %+.4f]"%(label,m,time.time()-t0,float(next((r["reward"] for r in recs if r["genome"]==g),float("nan")))),flush=True)
    return m
res={}
for i,r in enumerate(ctrl): res["ctrl%d"%i]=score(r["genome"],"control_seed%d"%i)
for i,r in enumerate(picks): res["best%d"%i]=score(r["genome"],"v7_best%d(t=%s)"%(i,r["t"]))
base=min(res["ctrl0"],res["ctrl1"])
print("\nCLEAN HOLDOUT SUMMARY (689 rows, never trained on by the entire v7 flow):",flush=True)
for k,v in sorted(res.items(),key=lambda kv:kv[1]): print("  %-10s %.4f  (%+0.4f vs better control)"%(k,v,v-base),flush=True)
json.dump({k:float(v) for k,v in res.items()},open(Z/"research"/"dream_rsi_v7"/"holdout.json","w"),indent=1)
print("DONE",flush=True)
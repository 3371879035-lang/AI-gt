"""Honest holdout check: retrain the engine's best genomes (and its seed controls) on the 2065 rows
that the whole run uses, then score them on the 689 rows no model in this run ever trains on."""
import os, sys, json, importlib.util, time
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
DATA=Z/"repro_repo"/"work/v20y_final_20260926"/"data"
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
D=load("distc", Z/"driver"/"distribution_x.py"); core=load("dioc", CODE/"data_io.py")
tr=core.read_train(DATA); x=tr[core.ALL_FEATURES].to_numpy(float); y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
FEATS=list(core.ALL_FEATURES)
folds={}
for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
              ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
              ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    folds[f]=np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
COVER=np.zeros(len(x),bool)
for f in folds: COVER[folds[f]]=True
DEV=np.where(COVER)[0]; HOLD=np.where(~COVER)[0]
led=Z/"research"/"dream_rsi_v3"/"ledger31.jsonl"
recs=[json.loads(l) for l in led.read_text(encoding="utf-8").splitlines() if l.strip()]
good=[r for r in recs if float(r["reward"])<9.0]
good.sort(key=lambda r: float(r["reward"]))
picks=good[:3]
ctrl=[r for r in recs if r["op"].startswith("seed")][:2]
print("holdout rows=%d | candidates=%d | control=%d" % (len(HOLD),len(picks),len(ctrl)),flush=True)
def score(g,label):
    t0=time.time()
    pred,meta=D.fit_predict(g,x[DEV],y[DEV],x[HOLD],seed=340001,feature_names=FEATS)
    t=np.asarray(pred[:,1],float); mae=float(np.abs(t-y[HOLD,1]).mean())
    print("  %-28s holdout MAE %.4f  (%.0fs) reward=%.4f" % (label,mae,time.time()-t0,float(next((r["reward"] for r in recs if r["key"]==label),float("nan")) if False else 0)),flush=True)
    return mae
res={}
for i,r in enumerate(ctrl): res["ctrl%d"%i]=score(r["genome"],"control_seed%d"%i)
for i,r in enumerate(picks): res["best%d"%i]=score(r["genome"],"engine_best%d"%i)
base=min(res["ctrl0"],res["ctrl1"])
print("\nSUMMARY  (holdout, 689 rows never used in this run)")
for k,v in res.items(): print("  %-10s %.4f  %+0.4f vs better control" % (k,v,v-base))
json.dump({k:float(v) for k,v in res.items()},open(Z/"research"/"dream_rsi_v3"/"holdout.json","w"),indent=1)
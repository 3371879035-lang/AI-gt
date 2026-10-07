"""Bagged apples-to-apples: engine's best recipe vs known-good control recipe, 8 seeds each,
trained ONLY on the 2065 rows, scored on the untouched 689-row holdout."""
import os, sys, json, importlib.util, time
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
DATA=Z/"repro_repo"/"work/v20y_final_20260926"/"data"; OUT=Z/"research"/"dream_rsi_v3"
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
sys.path.insert(0,r"Z:\driver")
ENG=load("eng",Z/"driver"/"dream_engine_v31.py") if False else None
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
recs=[json.loads(l) for l in (OUT/"ledger31.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
good=[r for r in recs if float(r["reward"])<9.0]; good.sort(key=lambda r: float(r["reward"]))
BEST=good[0]["genome"]
CTRL=dict(load("x",Z/"driver"/"distribution_x.py").DEFAULTS) if False else None
BASE=json.loads((CODE/"recipe.json").read_text(encoding="utf-8"))
CTRL={k:(list(v) if isinstance(v,list) else v) for k,v in BASE.items()}; CTRL["inner_fraction"]=0.3
SEEDS=list(range(340001,340009))
def bag(cfg,label):
    preds=[]
    for s in SEEDS:
        t0=time.time(); p,meta=D.fit_predict(cfg,x[DEV],y[DEV],x[HOLD],seed=s,feature_names=FEATS)
        tv=np.asarray(p[:,1],float); preds.append(tv)
        print("  %-8s seed %d MAE %.4f (%.0fs)"%(label,s,np.abs(tv-y[HOLD,1]).mean(),time.time()-t0),flush=True)
    P=np.stack(preds); m=float(np.abs(P.mean(0)-y[HOLD,1]).mean())
    print("  %-8s BAGGED(%d) MAE %.4f  | median %.4f"%(label,len(SEEDS),m,float(np.abs(np.median(P,0)-y[HOLD,1]).mean())),flush=True)
    return m,P.mean(0)
print("HOLDOUT n=%d | engine best key=%s (dev-fold reward %.4f)"%(len(HOLD),good[0]["key"],float(good[0]["reward"])),flush=True)
m1,p1=bag(BEST,"engine"); m2,p2=bag(CTRL,"control")
print("\nDELTA (engine - control) on untouched holdout: %+.4f s  [engine %.4f | control %.4f]"%(m1-m2,m1,m2),flush=True)
np.savez_compressed(OUT/"holdout_bagged.npz",engine=p1,control=p2)
print("DONE",flush=True)
"""Bagged apples-to-apples on the STRICTLY ISOLATED holdout: 8 seeds each, trained only on DEV(2065),
scored on HOLD(689). engine-best1 recipe vs the known-good control recipe (BASE+inner0.3)."""
import os,sys,json,time,importlib.util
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
ENG=good[1]["genome"] if len(good)>1 else good[0]["genome"]
CTRL={k:(list(v) if isinstance(v,list) else v) for k,v in BASE.items()}; CTRL["inner_fraction"]=0.3
print("engine key %s (dev reward %+.4f) vs control BASE+if0.3"%(good[1]["key"],float(good[1]["reward"])),flush=True)
res={}
for name,cfg in (("engine",ENG),("control",CTRL)):
    preds=[]
    for s in range(340001,340009):
        t0=time.time(); p,_=D.fit_predict(cfg,x[DEV],y[DEV],x[HOLD],seed=s,feature_names=FEATS)
        tv=np.asarray(p[:,1],float); preds.append(tv)
        print("  %-7s seed %d MAE %.4f (%.0fs)"%(name,s,np.abs(tv-y[HOLD,1]).mean(),time.time()-t0),flush=True)
    P=np.stack(preds); m=float(np.abs(P.mean(0)-y[HOLD,1]).mean())
    res[name]=m; print("  %-7s BAGGED(8) %.4f"%(name,m),flush=True)
print("\nISOLATED HOLDOUT, bagged vs bagged: engine %.4f | control %.4f | DELTA %+.4f"%(res["engine"],res["control"],res["engine"]-res["control"]),flush=True)
json.dump(res,open(Z/"research"/"dream_rsi_v7"/"holdout_bagged.json","w"),indent=1)
print("DONE",flush=True)
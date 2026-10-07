"""Engine recipe OOF on the SAME fold protocol our tickets use (2065 rows), 8 seeds, bagged.
Compare with T2loc 4.6978 / M6 4.7415 / RETRAINPOOL 4.6542."""
import os, sys, json, importlib.util, time
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
DATA=Z/"repro_repo"/"work/v20y_final_20260926"/"data"; OUT=Z/"research"/"dream_rsi_v3"
sys.path.insert(0,r"Z:\driver")
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
D=load("distc", Z/"driver"/"distribution_x.py"); core=load("dioc", CODE/"data_io.py")
import verified_eval as VE
SUB=VE.SUB; y=VE.y[SUB]; MS,M6,MEM,MDV,PARTS=VE._build()
tr=core.read_train(DATA); x=tr[core.ALL_FEATURES].to_numpy(float); yall=tr[["tap_iron","tap_time_len"]].to_numpy(float)
FEATS=list(core.ALL_FEATURES)
folds={}
for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
              ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
              ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    folds[f]=np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
recs=[json.loads(l) for l in (OUT/"ledger31.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
good=[r for r in recs if float(r["reward"])<9.0]; good.sort(key=lambda r: float(r["reward"]))
CFG=good[0]["genome"]; print("engine recipe key",good[0]["key"],"dev reward %.4f"%float(good[0]["reward"]),flush=True)
SEEDS=list(range(340001,340009)); FL=("dev0","dev1","dev2")
FC=np.zeros(len(x),int); POS=np.zeros(len(x),int)
n=len(x)
for ci,f in enumerate(FL):
    np.save  # noop
for ci,f in enumerate(FL):
    pass
import numpy as _np
FC=_np.full(n,-1); POS=_np.full(n,-1)
for ci,f in enumerate(FL):
    va=folds[f]; FC[va]=ci; POS[va]=_np.arange(len(va))
acc={f:[] for f in FL}
for s in SEEDS:
    for f in FL:
        va=folds[f]; mask=_np.ones(n,bool); mask[va]=False
        t0=time.time(); pred,meta=D.fit_predict(CFG,x[mask],yall[mask],x[va],seed=s,feature_names=FEATS)
        acc[f].append(_np.asarray(pred[:,1],float))
        print("  seed %d %s MAE %.4f (%.0fs)"%(s,f,_np.abs(acc[f][-1]-yall[va,1]).mean(),time.time()-t0),flush=True)
def to_sub(arrs):
    o=_np.zeros(len(SUB))
    for ci,f in enumerate(FL):
        m=FC[SUB]==ci; o[m]=_np.stack(arrs[f]).mean(0)[POS[SUB[m]]]
    return o
P=to_sub(acc)
print("\nENGINE bagged(%d) OOF MAE %.4f"%(len(SEEDS),_np.abs(P-y).mean()),flush=True)
print("  T2loc %.4f | M6 %.4f | MDV %.4f | MEM-mean %.4f"%(np.abs(0.5*MDV+0.5*M6-y).mean(),np.abs(M6-y).mean(),np.abs(MDV-y).mean(),np.abs(MEM.mean(0)-y).mean()),flush=True)
for f in FL:
    m=FC[SUB]==FC[folds[f][0]]
    print("  %s: engine %.4f  T2loc %.4f  M6 %.4f"%(f,np.abs(P[m]-y[m]).mean(),np.abs((0.5*MDV+0.5*M6)[m]-y[m]).mean(),np.abs(M6[m]-y[m]).mean()),flush=True)
np.savez_compressed(OUT/"engine_oof.npz",**({"f_"+f:_np.stack(acc[f]) for f in FL}),eng=P)
print("DONE",flush=True)
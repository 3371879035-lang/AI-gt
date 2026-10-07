"""Day-2 track A: derived features + cross-target joint training, STRICT isolation (train 2065 / score 689)."""
import os,sys,json,time,importlib.util
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
DATA=Z/"repro_repo"/"work/v20y_final_20260926"/"data"; OUT=Z/"research"/"day2_trackA"; OUT.mkdir(parents=True,exist_ok=True)
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
D=load("distc", Z/"driver"/"distribution_x.py"); core=load("dioc", CODE/"data_io.py")
tr=core.read_train(DATA); te=core.read_test(DATA)
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float); XE=te[core.ALL_FEATURES].to_numpy(float)
FE=list(core.ALL_FEATURES)
folds={}
for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
              ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
              ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    folds[f]=np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
COV=np.zeros(len(X),bool)
for f in folds: COV[folds[f]]=True
DEV=np.where(COV)[0]; HOLD=np.where(~COV)[0]
# engine's best genome from v7 (fallback: BASE+if0.3)
BASE=json.loads((CODE/"recipe.json").read_text(encoding="utf-8"))
g=dict(BASE); g["inner_fraction"]=0.3
led=Z/"research"/"dream_rsi_v7"/"ledger.jsonl"
if led.exists():
    recs=sorted([json.loads(l) for l in led.read_text(encoding="utf-8").splitlines() if l.strip() and json.loads(l).get("status")=="ok"],key=lambda r:float(r["reward"]))
    if recs: g=recs[0]["genome"]
print("genome used:",{k:g[k] for k in ("width","depth","learning_rate","weight_decay","inner_fraction","mode","backbone") if k in g},flush=True)
def add_feats(Xa, Xb, mode):
    A=[Xa]; B=[Xb]
    idx={n:i for i,n in enumerate(FE)}
    def col(M,n): return M[:,idx[n]] if n in idx else np.zeros(len(M))
    if mode in ("ratios","all"):
        for n,d in (("coal_rate","all_quality"),("oxygen","air_volume"),("hot_air_temp","furnace_top_temp_avg"),
                    ("total_press_diff","gas_rate"),("air_speed","air_volume")):
            if n in idx and d in idx:
                A.append((col(Xa,n)/(np.abs(col(Xa,d))+1e-6))[:,None]); B.append((col(Xb,n)/(np.abs(col(Xb,d))+1e-6))[:,None])
    if mode in ("ranks","all"):
        for n in ("coal_rate","hot_air_temp","air_volume","total_press_diff"):
            if n in idx:
                a=col(Xa,n); r=np.argsort(np.argsort(a))/len(a); A.append(r[:,None])
                b=col(Xb,n); r2=np.argsort(np.argsort(b))/len(b); B.append(r2[:,None])
    if mode in ("prods","all"):
        for n,d in (("coal_rate","hot_air_temp"),("oxygen","air_speed"),("total_press_diff","furnace_top_press")):
            if n in idx and d in idx:
                A.append((col(Xa,n)*col(Xa,d))[:,None]); B.append((col(Xb,n)*col(Xb,d))[:,None])
    return np.hstack(A), np.hstack(B)
runs=[("base recipe", g, "none", "time"),
      ("+derived all", dict(g), "all", "time"),
      ("joint iron+time", dict(g), "none", "both"),
      ("+derived & joint", dict(g), "all", "both")]
res={}
for name,gg,mode,scope in runs:
    Xa,Xb=add_feats(X,XE,mode)
    cfg=dict(gg); cfg["target_scope"]=scope
    t0=time.time()
    p,_=D.fit_predict(cfg,Xa[DEV],Y[DEV],Xa[HOLD],seed=340001,feature_names=None)
    tv=np.asarray(p[:,1],float); m=float(np.abs(tv-Y[HOLD,1]).mean())
    res[name]=m
    print("  %-18s HOLD MAE %.4f (%.0fs)"%(name,m,time.time()-t0),flush=True)
json.dump(res,open(OUT/"trackA.json","w"),indent=1)
best=min(res,key=res.get)
print("\nbest: %s %.4f | base %.4f | delta %+.4f"%(best,res[best],res["base recipe"],res[best]-res["base recipe"]),flush=True)
print("DONE",flush=True)
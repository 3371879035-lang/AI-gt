import sys, os, json, glob, importlib.util
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc", CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data"); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
folds={}
for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
              ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
              ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    folds[f]=np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
FL=("dev0","dev1","dev2")
mine={f:[] for f in FL}
for d in ("cfgpool","rndpool","xpool","newpool2","newpool4"):
    for p in sorted(glob.glob(str(Z/"research"/d/"pool"/"*.npz"))):
        bn=os.path.basename(p)
        if "__" not in bn: continue
        tag,seed=bn.split("__")[0],bn.split("__")[1]
        ok=True; v={}
        for f in FL:
            q=os.path.join(os.path.dirname(p),"%s__%s__%s.npz"%(tag,seed,f))
            if not os.path.exists(q): ok=False;break
            a=np.load(q)["time"]
            if len(a)!=len(folds[f]): ok=False;break
            v[f]=a
        if ok and os.path.exists(str(Z/"research"/d/("pred_%s_%s_full.npz"%(tag,seed)))):
            for f in FL: mine[f].append(v[f])
POOL={f:np.mean(np.stack(mine[f]),0) for f in FL}
tp={f:np.load(str(Z/"research"/"tabpfn"/("tabpfn_%s.npy"%f))) for f in ("dev1","dev2") if (Z/"research"/"tabpfn"/("tabpfn_%s.npy"%f)).exists()}
print("tabpfn folds saved:",list(tp),flush=True)
print("=== 跨折：在 A 上选 w，在 B 上评估 ===",flush=True)
for a,b in (("dev1","dev2"),("dev2","dev1")):
    va,vb=folds[a],folds[b]; Ta,Tb=Y[va,1],Y[vb,1]; Qa,Qb=POOL[a],POOL[b]
    best=(9e9,None)
    for w in np.arange(0.5,1.001,0.05):
        v=float(np.abs(w*Qa+(1-w)*tp[a]-Ta).mean())
        if v<best[0]: best=(v,w)
    w=best[1]
    ins=float(np.abs(w*Qa+(1-w)*tp[a]-Ta).mean())-float(np.abs(Qa-Ta).mean())
    oos=float(np.abs(w*Qb+(1-w)*tp[b]-Tb).mean())-float(np.abs(Qb-Tb).mean())
    print("  %s(选 w=%.2f, 折内 %+.4f) -> %s 折外 %+.4f"%(a,w,ins,b,oos),flush=True)
# 固定 w=0.9（无需选择）的跨折表现
for a,b in (("dev1","dev2"),("dev2","dev1")):
    va,vb=folds[a],folds[b]; Ta,Tb=Y[va,1],Y[vb,1]; Qa,Qb=POOL[a],POOL[b]
    g1=float(np.abs(0.9*Qa+0.1*tp[a]-Ta).mean())-float(np.abs(Qa-Ta).mean())
    g2=float(np.abs(0.9*Qb+0.1*tp[b]-Tb).mean())-float(np.abs(Qb-Tb).mean())
    print("  固定 w=0.90: %s %+.4f | %s %+.4f"%(a,g1,b,g2),flush=True)
print("DONE",flush=True)
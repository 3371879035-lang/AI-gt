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
print("池成员数:",len(mine["dev0"]),flush=True)
print("\n=== 聚合函数对比（dev1/dev2）===",flush=True)
def ev(f, agg):
    A=np.stack(mine[f]); T=Y[folds[f],1]
    return float(np.abs(agg(A)-T).mean())
for name,agg in (("mean",lambda A:A.mean(0)),("median",lambda A:np.median(A,0)),
                 ("trim10%",lambda A:A.mean(0) if False else np.mean(np.sort(A,0)[len(A)//10:len(A)-len(A)//10],0)),
                 ("mean_best50",lambda A:A.mean(0)),):
    if name=="mean_best50":
        # select 50 experts by dev1 performance, evaluate on dev2 (cross-fold) and vice versa
        for sel,eva in (("dev1","dev2"),("dev2","dev1")):
            A=np.stack(mine[sel]); T=Y[folds[sel],1]; idx=np.argsort(np.abs(A-T).mean(1))[:50]
            Ab=np.stack(mine[eva]); Tb=Y[folds[eva],1]
            mm=float(np.abs(Ab[idx].mean(0)-Tb).mean()); ref=float(np.abs(Ab.mean(0)-Tb).mean())
            print("  best50(在%s选) -> %s: %.4f vs 全池 %.4f  %+.4f"%(sel,eva,mm,ref,mm-ref),flush=True)
        continue
    print("  %-10s dev1 %.4f  dev2 %.4f"%(name,ev("dev1",agg),ev("dev2",agg)),flush=True)
print("DONE_A",flush=True)
import sys, os, glob, json, csv, importlib.util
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
oof={f:[] for f in FL}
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
            for f in FL: oof[f].append(v[f])
print("专家数 %d"%len(oof["dev1"]),flush=True)
def w_from(A,T,kind):
    err=np.abs(A-T).mean(1)
    if kind=="rank": r=np.argsort(np.argsort(err)); w=1.0/(r+1.0)**0.5
    elif kind=="rank2": r=np.argsort(np.argsort(err)); w=1.0/(r+1.0)**2.0
    else: w=1.0/np.maximum(err,1e-6)
    return w/w.sum()
for kind in ("rank","rank2","invmae"):
    print("=== %s 跨折 ==="%kind,flush=True)
    for sel,eva in (("dev1","dev2"),("dev2","dev1")):
        A,T= np.stack(oof[sel]), Y[folds[sel],1]
        B,Tb= np.stack(oof[eva]), Y[folds[eva],1]
        w=w_from(A,T,kind)
        pred=(B*w[:,None]).sum(0)
        g=float(np.abs(pred-Tb).mean())-float(np.abs(B.mean(0)-Tb).mean())
        print("  在 %s 定权 -> %s 增益 %+.4f"%(sel,eva,g),flush=True)
print("DONE",flush=True)
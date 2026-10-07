import sys, os, json, glob, importlib.util, itertools
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code"); OUT=Z/"research"/"tabpfn"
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
Q={f:np.mean(np.stack(mine[f]),0) for f in FL}
arr={}
for nm,pat in (("default","tabpfn_%s.npy"),("lowskew","tabpfn_lowskew_%s.npy"),("small","tabpfn_small_%s.npy")):
    d={}
    for f in ("dev1","dev2"):
        p=OUT/(pat%f)
        if p.exists(): d[f]=np.load(str(p))
    if len(d)==2: arr[nm]=d
print("可用变体:",list(arr),flush=True)
def mae(f,pred): return float(np.abs(pred-Y[folds[f],1]).mean())
def gain(f,pred): return mae(f,pred)-mae(f,Q[f])
combos=[("default",["default"]),("default+lowskew",["default","lowskew"]),("default+lowskew+small",["default","lowskew","small"]),
        ("lowskew+small",["lowskew","small"])]
for name,ms in combos:
    if any(m not in arr for m in ms): continue
    P={f:np.mean(np.stack([arr[m][f] for m in ms]),0) for f in ("dev1","dev2")}
    line="%-24s"%name
    for f in ("dev1","dev2"):
        line+=" | %s mae %.4f rho %.4f"%(f,mae(f,P[f]),float(np.corrcoef(P[f]-Y[folds[f],1],Q[f]-Y[folds[f],1])[0,1]))
    okw=[]
    for w in np.arange(0.02,0.31,0.02):
        g1=gain("dev1",(1-w)*Q["dev1"]+w*P["dev1"]); g2=gain("dev2",(1-w)*Q["dev2"]+w*P["dev2"])
        if g1<0 and g2<0: okw.append((round(w,2),round(g1,4),round(g2,4)))
    line+="\n  两折同为正的 w: %s"%(okw[:6] if okw else "无")
    print(line,flush=True)
print("DONE",flush=True)
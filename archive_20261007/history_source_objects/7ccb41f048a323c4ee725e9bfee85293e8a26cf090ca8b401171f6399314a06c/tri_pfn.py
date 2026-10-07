import sys, os, glob, json, importlib.util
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
P={k:{f:np.load(str(OUT/(pat%f))) for f in ("dev1","dev2")} for k,pat in
   (("d25","tabpfn_%s.npy"),("d35","tabpfn35_%s.npy"),("q","tabpfn_quant_%s.npy"))}
best=None
for w25 in np.arange(0.04,0.21,0.02):
    for w35 in np.arange(0.0,0.11,0.02):
        for wq in np.arange(0.0,0.07,0.02):
            if w25+w35+wq>0.30: continue
            g=[]
            for f in ("dev1","dev2"):
                T=Y[folds[f],1]; pred=(1-w25-w35-wq)*Q[f]+w25*P["d25"][f]+w35*P["d35"][f]+wq*P["q"][f]
                g.append(float(np.abs(pred-T).mean())-float(np.abs(Q[f]-T).mean()))
            if g[0]<0 and g[1]<0:
                s=g[0]+g[1]
                if best is None or s<best[0]: best=(s,round(w25,2),round(w35,2),round(wq,2),round(g[0],4),round(g[1],4))
print("三把最优: sum %+.4f  w25=%.2f w35=%.2f wq=%.2f -> dev1 %+.4f dev2 %+.4f"%best,flush=True)
print("对照 DUO(0.10/0.04/0):",flush=True)
for f in ("dev1","dev2"):
    T=Y[folds[f],1]; pred=0.86*Q[f]+0.10*P["d25"][f]+0.04*P["d35"][f]
    print("   %s %+.4f"%(f,float(np.abs(pred-T).mean())-float(np.abs(Q[f]-T).mean())),flush=True)
print("DONE",flush=True)
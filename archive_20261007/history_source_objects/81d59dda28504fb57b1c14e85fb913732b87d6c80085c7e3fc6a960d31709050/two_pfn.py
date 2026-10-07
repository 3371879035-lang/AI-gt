import sys, os, glob, json, importlib.util, itertools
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
P25={f:np.load(str(OUT/("tabpfn_%s.npy"%f))) for f in ("dev1","dev2")}
P35={f:np.load(str(OUT/("tabpfn35_%s.npy"%f))) for f in ("dev1","dev2")}
print("二维权重扫描（pool + w25*TabPFN2.5 + w35*TabPFN3.5），要求两折同时为正：",flush=True)
rows=[]
for w25 in np.arange(0,0.25,0.02):
    for w35 in np.arange(0,0.25,0.02):
        if w25+w35>0.34: continue
        g=[]
        for f in ("dev1","dev2"):
            T=Y[folds[f],1]; pred=(1-w25-w35)*Q[f]+w25*P25[f]+w35*P35[f]
            g.append(float(np.abs(pred-T).mean())-float(np.abs(Q[f]-T).mean()))
        if g[0]<0 and g[1]<0: rows.append((round(w25,2),round(w35,2),round(g[0],4),round(g[1],4),round(g[0]+g[1],4)))
rows.sort(key=lambda r:r[4])
for r in rows[:12]: print("  w25=%.2f w35=%.2f -> dev1 %+.4f dev2 %+.4f (sum %+.4f)"%r,flush=True)
print("共 %d 个组合两折为正"%len(rows),flush=True)
print("DONE",flush=True)
import sys, os, json, glob, importlib.util, csv
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code"); OUT=Z/"research"/"tabpfn"
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc", CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data"); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
sp=np.array([int(r["spout_no"]) for r in csv.DictReader(open(Z/"repro_repo"/"work/v20y_final_20260926"/"data"/"train_samples.csv",encoding="utf-8-sig"))])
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
tp={f:np.load(str(OUT/("tabpfn_%s.npy"%f))) for f in ("dev1","dev2")}
print("=== spout 条件权重（离线）===",flush=True)
for sel,eva in (("dev1","dev2"),("dev2","dev1")):
    best=None
    for w1 in np.arange(0,0.31,0.02):
        for w2 in np.arange(0,0.31,0.02):
            va=folds[sel]; T=Y[va,1]; s=sp[va]
            pred=np.where(s==1,(1-w1)*Q[sel]+w1*tp[sel],(1-w2)*Q[sel]+w2*tp[sel])
            g=float(np.abs(pred-T).mean())-float(np.abs(Q[sel]-T).mean())
            if best is None or g<best[0]: best=(g,round(w1,2),round(w2,2))
    g,w1,w2=best
    vb=folds[eva]; T=Y[vb,1]; s=sp[vb]
    pred=np.where(s==1,(1-w1)*Q[eva]+w1*tp[eva],(1-w2)*Q[eva]+w2*tp[eva])
    go=float(np.abs(pred-T).mean())-float(np.abs(Q[eva]-T).mean())
    print("  在 %s 选 w1=%.2f w2=%.2f (折内 %+.4f) -> %s 折外 %+.4f"%(sel,w1,w2,g,eva,go),flush=True)
# 固定组合 w1=w2=0.12 对照
for f in ("dev1","dev2"):
    T=Y[folds[f],1]; s=sp[folds[f]]
    g=float(np.abs(0.88*Q[f]+0.12*tp[f]-T).mean())-float(np.abs(Q[f]-T).mean())
    gsp=float(np.abs(np.where(s==1,0.82*Q[f]+0.18*tp[f],0.88*Q[f]+0.12*tp[f])-T).mean())-float(np.abs(Q[f]-T).mean())
    print("  %s: 固定 w=0.12 -> %+.4f | spout 分档(0.18/0.12) -> %+.4f"%(f,g,gsp),flush=True)
print("DONE",flush=True)
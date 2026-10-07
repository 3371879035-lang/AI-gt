import sys, os, glob, json, importlib.util, csv
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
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
def stats(f):
    A=np.stack(oof[f]); T=Y[folds[f],1]
    return A,T,folds[f]
def trim(A,q):
    S=np.sort(A,0); k=int(len(A)*q); return S[k:len(A)-k].mean(0) if k>0 else S.mean(0)
def rankw(A,T):
    err=np.abs(A-T).mean(1); r=np.argsort(np.argsort(err)); w=1.0/(r+1.0)**0.5; w=w/w.sum()
    return (A*w[:,None]).sum(0)
def invmae(A,T):
    err=np.abs(A-T).mean(1); w=1.0/np.maximum(err,1e-6); w=w/w.sum(); return (A*w[:,None]).sum(0)
print("%-28s %10s %10s"%("聚合变体","dev1","dev2"),flush=True)
base={}
for f in ("dev1","dev2"):
    A,T,_=stats(f); base[f]=float(np.abs(A.mean(0)-T).mean())
vars={}
for f in ("dev1","dev2"):
    A,T,mk=stats(f); s=sp[mk]
    vars[f]={"trim10":trim(A,0.10),"trim20":trim(A,0.20),"median":np.median(A,0),
             "trim10+median_sp2":np.where(s==1,trim(A,0.10),np.median(A,0)),
             "trim20+median_sp2":np.where(s==1,trim(A,0.20),np.median(A,0)),
             "rankw":rankw(A,T),"invmae":invmae(A,T),
             "trim10_then_tabpfn":None}
for nm in [k for k in vars["dev1"] if k!="trim10_then_tabpfn"]:
    g1=float(np.abs(vars["dev1"][nm]-Y[folds["dev1"],1]).mean())-base["dev1"]
    g2=float(np.abs(vars["dev2"][nm]-Y[folds["dev2"],1]).mean())-base["dev2"]
    print("%-28s %+10.4f %+10.4f %s"%(nm,g1,g2,"✅" if g1<0 and g2<0 else ""),flush=True)
# TabPFN 叠加到最佳截尾上
tp={f:np.load(str(Z/"research"/"tabpfn"/("tabpfn_%s.npy"%f))) for f in ("dev1","dev2")}
print("\n叠加 TabPFN 12%（在 trim10 池上）:",flush=True)
for f in ("dev1","dev2"):
    T=Y[folds[f],1]; p=0.88*vars[f]["trim10"]+0.12*tp[f]
    print("  %s %+.4f"%(f,float(np.abs(p-T).mean())-base[f]),flush=True)
print("DONE",flush=True)
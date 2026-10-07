"""Transductive/manifold smoothing test (labels-free, uses only official INPUTS):
P_smooth = (1-lam)*P + lam*(kNN-average of P) within the evaluation block.
Tested on (a) the 3 dev folds' pool columns, (b) the untouched 689-row holdout columns."""
import os, sys, json, glob, importlib.util
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
DATA=Z/"repro_repo"/"work/v20y_final_20260926"/"data"
sys.path.insert(0,r"Z:\driver")
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc", CODE/"data_io.py")
tr=core.read_train(DATA); X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
FEATS=list(core.ALL_FEATURES)
folds={}
for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
              ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
              ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    folds[f]=np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
FL=("dev0","dev1","dev2")
mu=X.mean(0); sd=X.std(0); sd[sd==0]=1.0; Xs=(X-mu)/sd
def smooth(P, Xb, k, lam):
    from sklearn.neighbors import NearestNeighbors
    nn=NearestNeighbors(n_neighbors=min(k+1,len(Xb))).fit(Xb)
    d,idx=nn.kneighbors(Xb)
    d=d[:,1:]; idx=idx[:,1:]
    w=1.0/np.maximum(d,1e-6); w=w/w.sum(1,keepdims=True)
    nb=(P[idx]*w).sum(1)
    return (1-lam)*P+lam*nb
# (a) dev folds: pool column
keep=[]
for d in ("cfgpool","rndpool","xpool","newpool2","newpool4"):
    for p in sorted(glob.glob(r"Z:\research"+"\\"+d+r"\pool\*.npz")):
        bn=os.path.basename(p)
        if "__" not in bn: continue
        vals={}; ok=True
        for f in FL:
            q=p.replace("__dev0","__"+f) if "__dev0" in bn else p
            if not os.path.exists(q): ok=False;break
            a=np.load(q)["time"]
            if len(a)!=len(folds[f]): ok=False;break
            vals[f]=a
        if ok: keep.append(vals)
POOL={f:np.mean(np.stack([v[f] for v in keep]),0) for f in FL}
print("=== (a) pool column on dev folds, transductive smoothing ===")
for f in FL:
    va=folds[f]; T=Y[va,1]; P=POOL[f]; base=float(np.abs(P-T).mean())
    out=[]
    for k in (5,10,20,50):
        for lam in (0.1,0.2,0.3,0.5):
            s=smooth(P, Xs[va], k, lam); out.append((float(np.abs(s-T).mean()),k,lam))
    out.sort()
    print("  %s base %.4f | best %s"%(f,base,["k=%d lam=%.1f -> %.4f (%+.4f)"%(o[1],o[2],o[0],o[0]-base) for o in out[:3]]))
print("\n=== (b) untouched 689-row holdout (engine/control columns) ===")
z=np.load(Z/"research"/"dream_rsi_v3"/"holdout_bagged.npz")
COVER=np.zeros(len(X),bool)
for f in FL: COVER[folds[f]]=True
HOLD=np.where(~COVER)[0]; T=Y[HOLD,1]
for name in ("engine","control"):
    P=z[name]; base=float(np.abs(P-T).mean())
    out=[]
    for k in (5,10,20,50):
        for lam in (0.1,0.2,0.3,0.5):
            s=smooth(P, Xs[HOLD], k, lam); out.append((float(np.abs(s-T).mean()),k,lam))
    out.sort()
    print("  %-8s base %.4f | best %s"%(name,base,["k=%d lam=%.1f -> %.4f (%+.4f)"%(o[1],o[2],o[0],o[0]-base) for o in out[:3]]))
print("DONE")
import numpy as np, json, glob
from pathlib import Path
Z=Path("Z:/"); ART=Path(r"D:\AI+钢铁2\research\20261002_until22\artifacts"); FL=("dev0","dev1","dev2")
E={}
for f in FL:
    with np.load(str(ART/("E235_WarmExpertSharpness__%s"%f)/"predictions.npz")) as z:
        E[f]={k:z[k].copy() for k in ("valid_idx","pred","truth")}
P141=np.load(str(Z/"research"/"pool141_dev.npz"))
P40={f:np.stack([np.load(str(Z/"research"/"poolT_folds"/("t_%d__%s.npz"%(s,f))))["time"] for s in range(500001,500041)]) for f in FL}
A={f:np.vstack([P141[f],P40[f]]) for f in FL}
# diverse experts with all 3 folds
keys={}
for q in sorted((Z/"research"/"div_pool_folds").glob("*.npz")):
    b,f=q.name.rsplit("__",1)[0], q.name.rsplit("__",1)[1][:-4]
    keys.setdefault(b,{})[f]=q
ok=[k for k,v in keys.items() if all(f in v for f in FL)]
print("diverse experts complete: %d"%len(ok))
B={f:np.stack([np.load(str(keys[k][f]))["time"] for k in ok]) for f in FL} if ok else None
def wmf(p,f):
    y=E[f]["truth"][:,1]; return float(np.abs(p-y).sum()/np.abs(y).sum())
def align(c,f):
    b=E[f]["pred"][:,1]; return c-(c.mean()-b.mean())
rows=[]
def ev(nm,col,f): return align(col,f)
for nm,M in (("181_med",lambda f:A[f]),("181+div_med",lambda f:np.vstack([A[f],B[f]]) if B is not None else A[f])):
    pass
cands={"A181_median":lambda f:np.median(A[f],0),
       "A181_mean":lambda f:A[f].mean(0),
       "A181_trim30":lambda f:(lambda S:S[int(len(S)*0.3):len(S)-int(len(S)*0.3)].mean(0))(np.sort(A[f],0))}
if B is not None:
    cands["AB_median"]=lambda f:np.median(np.vstack([A[f],B[f]]),0)
    cands["AB_mean"]=lambda f:np.vstack([A[f],B[f]]).mean(0)
    cands["AB_trim30"]=lambda f:(lambda S:S[int(len(S)*0.3):len(S)-int(len(S)*0.3)].mean(0))(np.sort(np.vstack([A[f],B[f]]),0))
    cands["B_median"]=lambda f:np.median(B[f],0)
out=[]
for nm,fn in cands.items():
    for w in (0.10,0.20,0.30,0.40):
        ds={}
        for f in FL:
            b=E[f]["pred"][:,1]; c=align(fn(f),f); t=(1-w)*b+w*c
            ds[f]=50.0*(wmf(b,f)-wmf(t,f))
        out.append((nm,w,float(np.mean(list(ds.values()))),min(ds.values()),ds))
out.sort(key=lambda r:-r[3])
print("%-14s %5s %9s %9s  %s"%("pool","w","mean","min","per-fold"))
for r in out[:12]: print("%-14s %5.2f %+9.4f %+9.4f  %s"%(r[0],r[1],r[2],r[3],{k:round(v,4) for k,v in r[4].items()}))
json.dump([{"pool":r[0],"w":r[1],"mean":r[2],"min":r[3],"per_fold":{k:float(v) for k,v in r[4].items()}} for r in out],open(r"Z:\research\div_pool_eval.json","w"),indent=1)
print("saved")
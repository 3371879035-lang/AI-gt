import numpy as np, json
from pathlib import Path
Z=Path("Z:/"); ART=Path(r"D:\AI+钢铁2\research\20261002_until22\artifacts"); FL=("dev0","dev1","dev2")
E={}
for f in FL:
    with np.load(str(ART/("E235_WarmExpertSharpness__%s"%f)/"predictions.npz")) as z:
        E[f]={k:z[k].copy() for k in ("valid_idx","pred","parent","truth")}
P141=np.load(str(Z/"research"/"pool141_dev.npz"))
P40={f:np.stack([np.load(str(Z/"research"/"poolT_folds"/("t_%d__%s.npz"%(s,f))))["time"] for s in range(500001,500041)]) for f in FL}
def wmf(p,f):
    y=E[f]["truth"][:,1]; return float(np.abs(p-y).sum()/np.abs(y).sum())
rows=[]
for b in (0.20,0.30,0.35):
    for c in (0.0,0.05,0.10,0.15):
        a=1.0-b-c
        if a<=0: continue
        ds={}
        for f in FL:
            inc=E[f]["pred"][:,1]; par=E[f]["parent"][:,1]; pool=np.median(np.vstack([P141[f],P40[f]]),0)
            pool=pool-(pool.mean()-inc.mean()); par=par-(par.mean()-inc.mean())
            t=a*inc+b*pool+c*par
            ds[f]=50.0*(wmf(inc,f)-wmf(t,f))
        rows.append(("3way_b%.2f_c%.2f"%(b,c),float(np.mean(list(ds.values()))),min(ds.values()),ds))
# also: pool + parent only (no E235) sanity
rows.sort(key=lambda r:-r[2])
print("%-18s %9s %9s  %s"%("recipe","mean","min","per-fold"))
for r in rows[:10]: print("%-18s %+9.4f %+9.4f  %s"%(r[0],r[1],r[2],{k:round(v,4) for k,v in r[3].items()}))
json.dump([{"recipe":r[0],"mean":r[1],"min":r[2],"per_fold":{k:float(v) for k,v in r[3].items()}} for r in rows],open(r"Z:\research\three_way.json","w"),indent=1)
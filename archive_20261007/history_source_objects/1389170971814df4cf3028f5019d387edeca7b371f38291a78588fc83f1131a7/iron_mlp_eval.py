import numpy as np, json
from pathlib import Path
Z=Path("Z:/"); ART=Path(r"D:\AI+钢铁2\research\20261002_until22\artifacts"); FL=("dev0","dev1","dev2")
E={}
for f in FL:
    with np.load(str(ART/("E235_WarmExpertSharpness__%s"%f)/"predictions.npz")) as z:
        E[f]={k:z[k].copy() for k in ("pred","truth")}
M={f:[] for f in FL}
for i in range(12):
    for f in FL:
        p=Z/"research"/"iron_mlp"/("m%d__%s.npz"%(i,f))
        if p.exists():
            with np.load(str(p)) as z: M[f].append(z["iron"])
print("members per fold:",{f:len(M[f]) for f in FL})
def wmf(p,f):
    y=E[f]["truth"][:,0]; return float(np.abs(p-y).sum()/np.abs(y).sum())
inc={f:wmf(E[f]["pred"][:,0],f) for f in FL}
print("incumbent:",{f:round(inc[f],6) for f in inc})
for nm,agg in (("median",np.median),("mean",lambda M,axis:np.mean(M,axis))):
    A={f:np.asarray(agg(np.stack(M[f]),0)) for f in FL}
    print("%s alone WMAPE: %s"%(nm,{f:round(wmf(A[f],f),6) for f in FL}))
print("\nblend (level-aligned) dS:")
best=None
for w in (0.1,0.2,0.3,0.4,0.5,0.6,0.7):
    for nm,fn in (("med",lambda f:np.median(np.stack(M[f]),0)),("mean",lambda f:np.mean(np.stack(M[f]),0))):
        ds={}
        for f in FL:
            b=E[f]["pred"][:,0]; c=fn(f); c=c-(c.mean()-b.mean())
            t=(1-w)*b+w*c; ds[f]=50.0*(inc[f]-wmf(t,f))
        m=float(np.mean(list(ds.values())))
        if best is None or m>best[1]: best=(nm,w,m,dict(ds))
        if nm=="med" or w in (0.2,0.4): print("  %-4s w=%.1f %s mean %+.4f"%(nm,w,{k:round(v,4) for k,v in ds.items()},m))
print("\nBEST:",best)
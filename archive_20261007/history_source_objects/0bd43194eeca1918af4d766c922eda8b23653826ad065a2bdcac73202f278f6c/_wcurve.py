import numpy as np, json
from pathlib import Path
Z=Path("Z:/"); ART=Path(r"D:\AI+钢铁2\research\20261002_until22\artifacts"); FL=("dev0","dev1","dev2")
E={}
for f in FL:
    with np.load(str(ART/("E235_WarmExpertSharpness__%s"%f)/"predictions.npz")) as z:
        E[f]={k:z[k].copy() for k in ("valid_idx","pred","truth")}
P141=np.load(str(Z/"research"/"pool141_dev.npz"))
P40={f:np.stack([np.load(str(Z/"research"/"poolT_folds"/("t_%d__%s.npz"%(s,f))))["time"] for s in range(500001,500041)]) for f in FL}
def wmf(p,f):
    y=E[f]["truth"][:,1]; return float(np.abs(p-y).sum()/np.abs(y).sum())
print("LOO yardstick: dS vs incumbent (positive=better)")
for w in (0.30,0.35,0.40,0.45,0.50):
    ds={}
    for f in FL:
        b=E[f]["pred"][:,1]; c=np.median(np.vstack([P141[f],P40[f]]),0); c=c-(c.mean()-b.mean())
        t=(1-w)*b+w*c; ds[f]=50.0*(wmf(b,f)-wmf(t,f))
    print("  w=%.2f mean %+8.4f min %+8.4f %s"%(w,np.mean(list(ds.values())),min(ds.values()),{k:round(v,4) for k,v in ds.items()}))
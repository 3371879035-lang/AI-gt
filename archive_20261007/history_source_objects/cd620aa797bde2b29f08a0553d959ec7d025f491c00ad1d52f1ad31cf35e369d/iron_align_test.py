import numpy as np, json
from pathlib import Path
Z=Path("Z:/"); ART=Path(r"D:\AI+钢铁2\research\20261002_until22\artifacts"); FL=("dev0","dev1","dev2")
E={}
for f in FL:
    with np.load(str(ART/("E235_WarmExpertSharpness__%s"%f)/"predictions.npz")) as z:
        E[f]={k:z[k].copy() for k in ("pred","truth")}
D={}
for f in FL:
    p=Z/"research"/"iron_norm"/("D256d3mlp__%s.npy"%f)
    D[f]=np.load(str(p))
def wmf(p,f,which=0):
    y=E[f]["truth"][:,which]; return float(np.abs(p-y).sum()/np.abs(y).sum())
print("incumbent iron WMAPE:",{f:round(wmf(E[f]["pred"][:,0],f),6) for f in FL})
print("pool MLP iron WMAPE :",{f:round(wmf(D[f],f),6) for f in FL})
print("\nRAW blend (no alignment):")
for w in (0.1,0.2,0.3,0.4):
    ds={}
    for f in FL:
        b=(1-w)*E[f]["pred"][:,0]+w*D[f]; ds[f]=50.0*(wmf(E[f]["pred"][:,0],f)-wmf(b,f))
    print("  w=%.2f %s mean %+.4f"%(w,{k:round(v,4) for k,v in ds.items()},np.mean(list(ds.values()))))
print("\nLEVEL-ALIGNED blend:")
best=None
for w in (0.1,0.2,0.3,0.4,0.5,0.6):
    ds={}; mae={}
    for f in FL:
        inc=E[f]["pred"][:,0]; c=D[f]; c=c-(c.mean()-inc.mean())
        b=(1-w)*inc+w*c
        ds[f]=50.0*(wmf(inc,f)-wmf(b,f)); mae[f]=float(np.abs(b-E[f]["truth"][:,0]).mean())
    m=np.mean(list(ds.values()))
    if best is None or m>best[1]: best=(w,m,dict(ds),dict(mae))
    print("  w=%.2f dS %s mean %+.4f | MAE %s"%(w,{k:round(v,4) for k,v in ds.items()},m,{k:round(v,3) for k,v in mae.items()}))
print("\nBEST:",best)
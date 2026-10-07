"""IRON pool evaluation on the E235 dev yardstick (works on whatever experts have all 3 folds)."""
import sys, numpy as np, json, glob, os
from pathlib import Path
Z=Path("Z:/"); ART=Path(r"D:\AI+钢铁2\research\20261002_until22\artifacts"); FL=("dev0","dev1","dev2")
DIR=Path(sys.argv[1]) if len(sys.argv)>1 else Z/"research"/"pool_iron_folds32"
with np.load(str(ART/"E235_WarmExpertSharpness__dev0"/"predictions.npz")) as z: pass
E={}
for f in FL:
    with np.load(str(ART/("E235_WarmExpertSharpness__%s"%f)/"predictions.npz")) as z:
        E[f]={k:z[k].copy() for k in ("valid_idx","pred","truth")}
# collect experts with all 3 folds
keys={}
for q in sorted(DIR.glob("*.npz")):
    base=q.name.rsplit("__",1)[0]
    keys.setdefault(base,{})[q.name.rsplit("__",1)[1][:-4]]=q
ok=[k for k,v in keys.items() if all(f in v for f in FL)]
print("experts with 3 folds: %d"%len(ok))
if not ok: sys.exit(0)
IR={f:np.stack([np.load(str(keys[k][f]))["iron"] for k in ok]) for f in FL}
TM={f:np.stack([np.load(str(keys[k][f]))["time"] for k in ok]) for f in FL}
def wmf_mean(p,f,which):
    y=E[f]["truth"][:,which]; return float(np.abs(p-y).sum()/np.abs(y).sum())
def med(M,f,which,inc):
    c=np.median(M,0); return c-(c.mean()-inc.mean())
print("\n--- iron: candidate alone vs incumbent (WMAPE_iron) ---")
for nm,fn in (("median",np.median),("mean",lambda M,axis: M.mean(0)),):
    pass
inc_iron={f:E[f]["pred"][:,0] for f in FL}
base={f:wmf_mean(inc_iron[f],f,0) for f in FL}
print("incumbent iron WMAPE:",{f:round(base[f],6) for f in FL})
for nm,agg in (("median",lambda M:np.median(M,0)),("mean",lambda M:M.mean(0)),
               ("trim30",lambda M:(lambda S:S[int(len(S)*0.3):len(S)-int(len(S)*0.3)].mean(0))(np.sort(M,0)))):
    p={f:agg(IR[f]) for f in FL}; p={f:p[f]-(p[f].mean()-inc_iron[f].mean()) for f in FL}
    w={f:wmf_mean(p[f],f,0) for f in FL}
    ds={f:50.0*(base[f]-w[f]) for f in FL}
    print("  %-7s abs %s | dS %s mean %+.4f"%(nm,{k:round(v,6) for k,v in w.items()},{k:round(v,4) for k,v in ds.items()},np.mean(list(ds.values()))))
print("\n--- iron: blend incumbent + pool (dS, + = better) ---")
res=[]
for nm,agg in (("median",lambda M:np.median(M,0)),("mean",lambda M:M.mean(0))):
    for wgt in (0.05,0.10,0.20,0.30,0.50):
        ds={}
        for f in FL:
            c=agg(IR[f]); c=c-(c.mean()-inc_iron[f].mean())
            b=(1-wgt)*inc_iron[f]+wgt*c
            ds[f]=50.0*(base[f]-wmf_mean(b,f,0))
        res.append((nm,wgt,float(np.mean(list(ds.values()))),min(ds.values()),ds))
        print("  %-7s w=%.2f mean %+8.4f min %+8.4f %s"%(nm,wgt,np.mean(list(ds.values())),min(ds.values()),{k:round(v,4) for k,v in ds.items()}))
print("\n--- time (sanity: should match the pinned pool time columns) ---")
inc_t={f:E[f]["pred"][:,1] for f in FL}; bt={f:wmf_mean(inc_t[f],f,1) for f in FL}
for wgt in (0.10,0.20,0.30):
    ds={}
    for f in FL:
        c=np.median(TM[f],0); c=c-(c.mean()-inc_t[f].mean())
        b=(1-wgt)*inc_t[f]+wgt*c
        ds[f]=50.0*(bt[f]-wmf_mean(b,f,1))
    print("  time median w=%.2f: %s mean %+.4f"%(wgt,{k:round(v,4) for k,v in ds.items()},np.mean(list(ds.values()))))
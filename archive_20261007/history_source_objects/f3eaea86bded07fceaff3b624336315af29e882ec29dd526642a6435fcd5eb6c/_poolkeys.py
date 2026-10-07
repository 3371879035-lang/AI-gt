import numpy as np, glob, os
from pathlib import Path
Z=Path("Z:/")
seen={}
for d in ("cfgpool","rndpool","xpool","newpool2","newpool4"):
    fs=sorted((Z/"research"/d/"pool").glob("*.npz"))
    if not fs: continue
    f=fs[0]
    with np.load(str(f)) as z: keys=z.files
    seen[d]=(f.name,keys)
    print("%-9s sample=%s keys=%s"%(d,f.name,keys))
fs=sorted((Z/"research"/"poolT_folds").glob("*.npz"))
with np.load(str(fs[0])) as z: print("poolT_folds sample keys:",z.files)
print("full pool files total:",sum(len(list((Z/'research'/d/'pool').glob('*.npz'))) for d in ('cfgpool','rndpool','xpool','newpool2','newpool4')))
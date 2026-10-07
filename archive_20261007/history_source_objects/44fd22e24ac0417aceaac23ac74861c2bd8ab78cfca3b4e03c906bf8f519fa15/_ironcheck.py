import numpy as np, glob
from pathlib import Path
fs=sorted(Path(r"Z:\research\pool_iron_folds32").glob("*__dev0.npz"))[:3]
for f in fs:
    with np.load(str(f)) as z: a=z["iron"]
    print(f.name,"iron mean %.2f std %.2f min %.1f max %.1f"%(a.mean(),a.std(),a.min(),a.max()))
with np.load(r"Z:\research\pool_iron_folds32\k_cfgpool_c2_340003__dev0.npz") as z:
    print("half-missing? keys:",z.files)
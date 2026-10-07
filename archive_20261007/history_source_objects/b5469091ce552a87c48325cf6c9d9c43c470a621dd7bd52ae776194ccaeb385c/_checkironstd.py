import numpy as np
from pathlib import Path
fs=sorted(Path(r"Z:\research\iron_pool_pilot").glob("*__dev0.npz"))[:4]
for f in fs:
    with np.load(str(f)) as z: a=z["iron"]
    print(f.name,"std %.4f min %.2f max %.2f  nunique %d"%(a.std(),a.min(),a.max(),len(np.unique(np.round(a,6)))))
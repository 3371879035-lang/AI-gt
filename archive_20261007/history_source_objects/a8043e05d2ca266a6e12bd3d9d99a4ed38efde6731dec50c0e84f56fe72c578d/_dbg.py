from pathlib import Path
import numpy as np
Z=Path("Z:/")
R=Z.joinpath("research")
print("R exists:",R.exists(),"  is_dir:",R.is_dir())
ds=sorted([d for d in R.iterdir() if d.is_dir()])
print("dirs:",len(ds))
hit=0
for dd in ds:
    fs=sorted(dd.glob("*.npy"))
    if not fs: continue
    if any("dev" in q.name for q in fs):
        hit+=1
        if hit<=5: print(" ",dd.name,[q.name for q in fs][:6])
print("dirs with dev npy:",hit)
dd=R/"iron3"
print("iron3 exists:",dd.exists())
print("glob iron3:",[q.name for q in dd.glob("*.npy")][:6])
print("glob str:",len(list(Path("Z:/research/iron3").glob("*.npy"))))
a=np.load(str(R/"iron3"/"iron_lowskew_dev0.npy")); print("len",a.shape,"mean",a.mean())
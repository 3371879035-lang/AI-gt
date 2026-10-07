import numpy as np
from pathlib import Path
Z=Path("Z:/"); OUT=Z/"GPU_KIT"/"data"
P=np.load(str(Z/"research"/"iron_w07_oof.npy"))
T=np.load(str(Z/"research"/"iron_w07_test_parent.npy"))
ids_iron=np.array([float(x) for x in (Z/"REPRO_KIT_POOL141"/"inputs"/"e235_iron.txt").read_text(encoding="utf-8").split()])
np.savez_compressed(str(OUT/"base.npz"), iron_train=P[:,0], iron_test=ids_iron, time_train=P[:,1], time_test=T[:,1])
print("base.npz saved:", {k:np.load(str(OUT/'base.npz'))[k].shape for k in ("iron_train","iron_test","time_train","time_test")})
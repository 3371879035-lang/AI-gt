"""Build candidate full (322) time columns from pinned SELF-TRAINED inputs."""
import numpy as np, json
from pathlib import Path
Z=Path("Z:/"); KIT=Z/"REPRO_KIT_POOL141"; LVL=126.24783052173914
with np.load(str(KIT/"inputs"/"experts_full_time.npz")) as z: A141=z["pool"]
A40=np.stack([np.load(str(Z/"research"/"poolT"/("t_%d.npy"%s))) for s in range(500001,500041)])
print("141:",A141.shape,"40:",A40.shape)
A181=np.vstack([A141,A40])
def align(t): return t-(t.mean()-LVL)
cols={
 "SELF181_median": align(np.median(A181,0)),
 "SELF181_trim0.30": align((lambda S:S[int(len(S)*0.30):len(S)-int(len(S)*0.30)].mean(0))(np.sort(A181,0))),
 "SELF181_mean": align(A181.mean(0)),
 "SELF141_median": align(np.median(A141,0)),
 "SELF181_median_w40_new": align(0.6*np.median(A141,0)+0.4*np.median(A40,0)),
}
np.savez_compressed(str(Z/"research"/"self_time_full.npz"),**cols)
for k,v in cols.items(): print("%-24s mean %.6f  std %.4f"%(k,v.mean(),v.std()))
print("saved Z:\\research\\self_time_full.npz")
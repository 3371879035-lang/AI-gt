import json, glob, sys
from pathlib import Path
import numpy as np
Z = Path("Z:/"); SRC = Z/"research"/"dream_engine"; DST = Z/"research"/"newpool"/"pool"
n = 0
for p in sorted(glob.glob(str(SRC/"*.npz"))):
    tag = Path(p).stem
    with np.load(p) as z:
        for f in ("dev0","dev1","dev2"):
            if f in z.files:
                out = DST/("%s__%s.npz" % (tag, f))
                np.savez_compressed(out, time=z[f]); n += 1
print("promoted world-members copied into the eval pool:", n)

import sys, time
from pathlib import Path
import numpy as np
Z = Path("Z:/"); REPO = Z/"repro_repo"
sys.path.insert(0, str(REPO/"work/v20y_final_20260926"))
import joblib
p = REPO/"work/v20y_final_20260926/models/pipeline.joblib"
t0 = time.time()
try:
    m = joblib.load(p)
    print("loaded", type(m).__name__, "in %.1fs" % (time.time()-t0))
    hdr = (REPO/"work/v20y_final_20260926/data/train_features.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    X = np.genfromtxt(REPO/"work/v20y_final_20260926/data/train_features.csv", delimiter=",", dtype=float, skip_header=1)[:, 1:]
    import inspect
    print("predict attrs:", [a for a in dir(m) if "predict" in a][:5])
    try:
        pr = m.predict(X[:5]); print("predict head shape", np.shape(pr))
    except Exception as e:
        print("predict failed:", str(e)[:200])
except Exception as e:
    print("LOAD FAIL:", str(e)[:300])

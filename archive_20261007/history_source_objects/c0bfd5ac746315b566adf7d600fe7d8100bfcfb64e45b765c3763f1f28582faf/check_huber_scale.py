import numpy as np, glob
from pathlib import Path
Z = Path("Z:/")
# fold-trained huber members (used in the validated experiment)
P = None
import sys; sys.path.insert(0, r"Z:\driver")
from _common import load_all, t_of
X, names, Y, parent_t, cover, folds, n = load_all()
y = Y[:, 1]
d_all = []
for f in ("dev0","dev1","dev2"):
    va = np.asarray(folds[f]["valid"])
    P = np.stack([t_of(t, s, f) for t, s in (("base",260927),("base",260928),("base",260931),("base",260932),("base",260933),("base",260934))]).mean(0)
    arrs = []
    for p in glob.glob(str(Z/"research"/"newpool"/"pool") + ("/hub*__%s.npz" % f)):
        arrs.append(np.load(p)["time"])
    if arrs:
        H = np.mean(arrs, axis=0)
        d = H - P
        d_all.append((f, len(arrs), float(np.mean(np.abs(d))), float(np.max(np.abs(d)))))
for f, k, ma, mx in d_all:
    print("fold %s: %d huber members | deviation from parent: mean|d|=%.3f s  max|d|=%.3f s" % (f, k, ma, mx))
# deployment huber (full-train) deviation vs the pool-aug baseline
t2 = np.genfromtxt(r"D:\AI+钢铁\T2_repro_kit\result.csv", delimiter=",", dtype=None, encoding="utf-8", names=True)
t2t = np.array([float(x) for x in t2["pred_tap_time_len"]])
Hf = np.load(str(Z/"research"/"huber_full"/"hub_263101.npz"))["pred"]
Hf = Hf[:, 1] if Hf.ndim > 1 and Hf.shape[1] > 1 else Hf.ravel()
print("deployment huber (full-train): deviation from T2 time: mean|d|=%.3f s  max|d|=%.3f s" % (float(np.mean(np.abs(Hf-t2t))), float(np.max(np.abs(Hf-t2t)))))

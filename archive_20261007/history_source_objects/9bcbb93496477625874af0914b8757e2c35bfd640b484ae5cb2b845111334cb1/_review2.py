import hashlib, json, zipfile
from pathlib import Path
import numpy as np
def load(b):
    ls = b.decode("utf-8-sig").splitlines()
    ids = [l.split(",")[0] for l in ls[1:]]
    ir = np.array([float(l.split(",")[1]) for l in ls[1:]])
    tt = np.array([float(l.split(",")[2]) for l in ls[1:]])
    return ids, ir, tt
t2p = Path(r"D:\AI+钢铁\T2_repro_kit\result.csv")
ids2, ir2, tt2 = load(t2p.read_bytes())
# official receipts: (label, official time wmape)
official = {"ProductAugmented": 0.034810, "T1": 0.034766, "T2": 0.034711, "R25_RG12Ratio32": 0.034839,
            "union29": 0.034763, "union29med": 0.034789}
# search candidate csvs: champion + r25 kit + any result.csv under the overnight research dirs
hits = {}
for f in [Path(r"D:\AI+钢铁\T2_repro_kit\champion\ProductAugmented_322_result.csv")]:
    if f.exists(): hits["ProductAugmented"] = f.read_bytes()
for root in [Path(r"D:\AI+钢铁\research\overnight_20260929\final_r25_kit"), Path(r"D:\AI+钢铁\research\overnight_20260929\final_r25_full"),
             Path(r"Z:\research"), Path(r"D:\AI+钢铁\research")]:
    if not root.exists(): continue
    for f in list(root.rglob("*result*.csv"))[:400]:
        try: b = f.read_bytes()
        except Exception: continue
        if b[:60].count(b",") < 2: continue
        try: ids, ir, tt = load(b)
        except Exception: continue
        if ids != ids2: continue
        hits.setdefault(str(f), b)
print("%-52s %8s %9s %9s %9s" % ("file", "official", "signed_dev", "mean|dev|", "max|dev|"))
for name, b in hits.items():
    try: ids, ir, tt = load(b)
    except Exception: continue
    d = tt - tt2
    lab = next((k for k in official if k.lower().replace("_", "") in name.lower().replace("_", "").replace("-", "")), name)
    off = official.get(lab)
    print("%-52s %8s %+9.4f %9.4f %9.4f" % (Path(name).name if isinstance(name, str) else name,
          ("%.6f" % off) if off else "-", float(np.mean(d)), float(np.mean(np.abs(d))), float(np.max(np.abs(d)))))
print()
print("official time_wmape ordering (best first):")
for k, v in sorted(official.items(), key=lambda x: x[1]): print("   %-18s %.6f  (vs T2 %+0.6f)" % (k, v, v - official["T2"]))

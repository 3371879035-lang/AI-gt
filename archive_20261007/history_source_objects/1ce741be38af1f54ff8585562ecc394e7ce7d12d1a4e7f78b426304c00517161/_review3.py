from pathlib import Path
import numpy as np
def load(b):
    ls = b.decode("utf-8-sig").splitlines()
    ids = [l.split(",")[0] for l in ls[1:]]
    tt = np.array([float(l.split(",")[2]) for l in ls[1:]]); ir = np.array([float(l.split(",")[1]) for l in ls[1:]])
    return ids, ir, tt
t2 = load(Path(r"D:\AI+钢铁\T2_repro_kit\result.csv").read_bytes())
rows = []
for root in [Path(r"D:\AI+钢铁\research\overnight_20260929"), Path(r"Z:\research")]:
    if not root.exists(): continue
    for f in root.rglob("*result*.csv"):
        try:
            ids, ir, tt = load(f.read_bytes())
        except Exception: continue
        if ids != t2[0]: continue
        d = tt - t2[2]
        rows.append((float(np.mean(d)), float(np.mean(np.abs(d))), str(f)))
rows = sorted(set(rows), key=lambda r: r[0])
print("%-52s %9s %9s" % ("research-dir result csvs", "signed", "mean|dev|"))
for a, b, p in rows:
    print("%-52s %+9.4f %9.4f" % (p.replace("D:\\AI+钢铁\\", "...\\").replace("Z:\\research\\", "Z:...\\")[-52:], a, b))

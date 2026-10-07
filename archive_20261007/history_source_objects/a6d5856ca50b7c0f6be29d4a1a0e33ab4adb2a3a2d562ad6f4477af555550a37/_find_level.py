import csv, zipfile, json
from pathlib import Path
import numpy as np
D=Path(r"D:\AI+钢铁1"); LVL=126.24783052173914
print("目标 LEVEL = %.14f"%LVL)
cands={}
for zp in D.glob("求放过_*.zip"):
    if "_verify_" in zp.name: continue
    try:
        z=zipfile.ZipFile(zp)
        if "result.csv" not in z.namelist(): continue
        r=list(csv.reader(z.read("result.csv").decode("utf-8-sig").splitlines()))[1:]
        t=np.array([float(x[2]) for x in r])
        if len(t)==322: cands[zp.stem]=t.mean()
    except Exception: pass
hit=[k for k,v in cands.items() if abs(v-LVL)<1e-12]
print("均值恰好等于 LEVEL 的票:",hit if hit else "无")
near=sorted(cands.items(), key=lambda kv: abs(kv[1]-LVL))[:6]
print("\n最接近 LEVEL 的 6 个时间列均值:")
for k,v in near: print("   %-52s %.12f  (差 %+.3e)"%(k,v,v-LVL))
print("\nE235 包时间列均值:", 126.247831001)

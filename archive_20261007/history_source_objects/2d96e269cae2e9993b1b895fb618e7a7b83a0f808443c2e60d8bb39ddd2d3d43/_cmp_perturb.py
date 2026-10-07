import csv
from pathlib import Path
import numpy as np
def col(p,idx=2):
    return np.array([float(r[idx]) for r in list(csv.reader(Path(p).open(encoding="utf-8-sig")))[1:]])
orig=Path(r"D:\AI+钢铁5\_e235_repro\result.csv")
pert=Path(r"D:\AI+钢铁5\_e235_perturb\result.csv")
print("扰动实验：",pert.exists())
if pert.exists():
    a=col(orig); b=col(pert)
    print("  时间列 原 vs 扰动: max|Δ|=%.4f  mean|Δ|=%.4f → 随特征变化=%s"%(np.abs(a-b).max(),np.abs(a-b).mean(),bool(np.abs(a-b).max()>0)))
    ai=np.array([float(r[1]) for r in list(csv.reader(orig.open(encoding="utf-8-sig")))[1:]])
    bi=np.array([float(r[1]) for r in list(csv.reader(pert.open(encoding="utf-8-sig")))[1:]])
    print("  铁列(父代) 原 vs 扰动: max|Δ|=%.4f（父代模型也随特征变化）"%np.abs(ai-bi).max())

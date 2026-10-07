import json, collections
from pathlib import Path
K=Path(r"D:\AI+钢铁5\复赛提交文档\02_模型文件\time")
keys=json.loads((K/"expert_keys.json").read_text(encoding="utf-8"))
print("专家数:",len(keys))
print("前5个:",keys[:5])
c=collections.Counter(tuple(k[:2]) for k in keys)
print("\n按 (family, variant) 统计:")
for k,v in sorted(c.items()): print("  ",k,v)
seeds=[int(k[2]) for k in keys]
print("\n种子范围:",min(seeds),"-",max(seeds),"数量",len(set(seeds)))
import numpy as np
with np.load(K/"experts_full_time.npz") as z: print("专家预测矩阵:",z["pool"].shape)
pt=sorted(p.name for p in (K/"poolT").glob("t_*.npy"))
print("poolT 文件:",len(pt),pt[:3],"...",pt[-1])
a=np.load(K/"poolT"/"t_500001.npy"); print("poolT 单文件形状:",a.shape, a.dtype)

import json
from pathlib import Path
import numpy as np
R=Path(r"D:\AI+钢铁5\复赛提交文档")
K=R/"02_模型文件/time"
keys=json.loads((K/"expert_keys.json").read_text(encoding="utf-8"))
with np.load(K/"experts_full_time.npz") as z: P=z["pool"]
got=np.load(r"D:\AI+钢铁5\_retrain\c10_340001.npy")
print("重训专家:",keys[0])
print("  重训 time_mean %.6f | 随包 time_mean %.6f | 差值均值 %+.6f"%(got.mean(),P[0].mean(),got.mean()-P[0].mean()))
d=np.abs(got-P[0])
print("  max|Δ|=%.6g  mean|Δ|=%.6g  相同(1e-9)=%s"%(d.max(),d.mean(),bool(np.allclose(got,P[0],atol=1e-9))))
print("  前5个值 重训:",np.round(got[:5],4))
print("  前5个值 随包:",np.round(P[0][:5],4))

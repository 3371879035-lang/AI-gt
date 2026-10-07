from pathlib import Path
import numpy as np
K=Path(r"D:\AI+钢铁5\复赛提交文档\02_模型文件\time")
got=np.load(r"D:\AI+钢铁5\_retrain\poolT_500001.npy")
ref=np.load(K/"poolT"/"t_500001.npy")
d=np.abs(got-ref)
print("poolT/500001：max|Δ|=%.6g  mean|Δ|=%.6g  完全相同=%s"%(d.max(),d.mean(),bool(np.array_equal(got,ref))))
print("  重训前5:",np.round(got[:5],4))
print("  随包前5:",np.round(ref[:5],4))

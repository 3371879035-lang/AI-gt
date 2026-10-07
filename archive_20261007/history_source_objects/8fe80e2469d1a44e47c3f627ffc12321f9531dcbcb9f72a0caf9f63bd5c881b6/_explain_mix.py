import csv, json
from pathlib import Path
import numpy as np
N=Path(r"D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-复赛-张一涵")
T=N/"AIC-2026-53177580-模型文件"
e=[float(r[2]) for r in list(csv.reader((T/"time/e235_time_package_result.csv").open(encoding="utf-8-sig")))[1:]]
A141=np.load(T/"time/experts_full_time.npz")["pool"]
A40=np.stack([np.load(T/"time/poolT"/("t_%d.npy"%s)) for s in range(500001,500041)])
pool=np.median(np.vstack([A141,A40]),0)
final=[float(r[2]) for r in list(csv.reader((N/"AIC-2026-53177580-结果文档/result.csv").open(encoding="utf-8-sig")))[1:]]
print("以第 0 行为例（单位：分钟）")
print("  E235 暖专家列           : %.4f   ← 占 70%% 权重"%e[0])
print("  181 专家中位数          : %.4f   ← 占 30%% 权重"%pool[0])
print("  0.70×%.4f + 0.30×%.4f = %.4f"%(e[0],pool[0],0.70*e[0]+0.30*pool[0]))
print("  提交文件里这一行的时长值: %.4f （再做了极小整体平移后的结果）"%final[0])
print()
print("整列三个成分与最终列的关系（相关系数）:")
print("  corr(E235列, 最终列) = %.6f"%np.corrcoef(e,final)[0,1])
print("  corr(181中位, 最终列) = %.6f"%np.corrcoef(pool,final)[0,1])
print("  E235 列均值 %.4f | 181 中位均值 %.4f | 最终列均值 %.4f"%(np.mean(e),np.mean(pool),np.mean(final)))

import numpy as np, json, hashlib
from pathlib import Path
S=Path(r'D:\AI+钢铁5\FTL_结果_20261005')
z=np.load(S/'yardstick.npz'); folds={k:z[k] for k in z.files}
def wm(p,y): return float(np.abs(p-y).sum()/np.abs(y).sum())
base=[folds['dev%d_base'%f][:,0] for f in range(3)]; yv=[folds['dev%d_y'%f][:,0] for f in range(3)]
inc=[wm(base[f],yv[f]) for f in range(3)]
FL=[np.load(S/'fttsL_iron_f%d.npy'%f)[:,0] for f in range(3)]
lines=[]
lines.append("# FT-L 实验存档（d=96 / 4 层 / 450 epoch / 8 seed，全 CUDA）")
lines.append("")
lines.append("启动 2026-10-05 20:21；iron 三折 OOF 于 20:30 全部产出；time 目标的后继训练进程未完成（日志为空、无 time npy）——不影响判定，因为本票只使用 iron 信号（time 列逐字节沿用官方 96.5146 票）。")
lines.append("")
lines.append("## 一、dev 判定（yardstick 3 折 689/688/688，协议与官方一致）")
lines.append("")
lines.append("| w | fold0 | fold1 | fold2 | min | mean |")
lines.append("|---|---|---|---|---|---|")
for w in (0.02,0.04,0.06,0.08,0.10):
    g=[]
    for f in range(3):
        c=FL[f]-(FL[f].mean()-base[f].mean()); g.append(inc[f]-wm((1-w)*base[f]+w*c,yv[f]))
    lines.append("| %.2f | %+.5f | %+.5f | %+.5f | %+.5f | %+.5f |"%(w,g[0],g[1],g[2],min(g),np.mean(g)))
lines.append("")
lines.append("incumbent 三折 WMAPE: "+", ".join("%.5f"%x for x in inc))
lines.append("")
lines.append("**最优 w=0.02 → min -0.00001 / mean +0.00001（有折为负）**")
lines.append("")
lines.append("## 二、与已有家族对比（同一 yardstick 口径）")
lines.append("")
lines.append("| 家族 | min | mean | 最优 w | 结论 |")
lines.append("|---|---|---|---|---|")
lines.append("| F2（FT 2seed, 300ep, d64/l3） | +0.00002 | +0.00005 | 0.06 | 进解 |")
lines.append("| F8（FT 8seed, 300ep） | +0.00001 | +0.00003 | 0.04 | 进解 |")
lines.append("| **FL（FT 8seed, 450ep, d96/l4）** | **-0.00001** | **+0.00001** | 0.02 | **不进解** |")
lines.append("")
lines.append("三家族网格最优解：w_F2=0.06 + w_F8=0.02, **w_FL=0.00**（min +0.00003 / mean +0.00006）")
lines.append("")
lines.append("## 三、结论")
lines.append("- FT-L 容量放大/训练加长**没有**带来更好折间增益（反而出现负折），因此**不产生新票**；")
lines.append("- 最终提交票仍为 `求放过_tickets_20261005.zip` 内的 **DREAMFTX08**（最强，dev min +0.00003 / mean +0.00006），另外 DREAMFTT05 / DREAMFTT08 一并提交。")
lines.append("")
lines.append("## 四、产物清单（本目录）")
for p in sorted(S.iterdir()):
    if p.name!='README_FTL.md':
        lines.append("- `%s`  %d bytes  sha256 %s"%(p.name,p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest()[:32]))
(S/'README_FTL.md').write_text("\n".join(lines),encoding='utf-8')
print("\n".join(lines[:40]))

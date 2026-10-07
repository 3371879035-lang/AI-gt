import numpy as np, hashlib
from pathlib import Path
S=Path(r'D:\AI+钢铁5\FTL_结果_20261005')
z=np.load(S/'yardstick.npz'); folds={k:z[k] for k in z.files}
def wm(p,y): return float(np.abs(p-y).sum()/np.abs(y).sum())
base=[folds['dev%d_base'%f][:,0] for f in range(3)]; yv=[folds['dev%d_y'%f][:,0] for f in range(3)]
inc=[wm(base[f],yv[f]) for f in range(3)]
FL=[np.load(S/f'fttsL_iron_f{f}.npy')[:,0] for f in range(3)]
L=[]
L.append("# FT-L 实验存档（d=96 / 4 层 / 450 epoch / 8 seed，全 CUDA）")
L.append("")
L.append("启动 2026-10-05 20:21；iron 三折 OOF 于 20:30 全部产出；time 目标的后继训练进程未完成（日志为空、无 time npy）")
L.append("——不影响判定：本实验只使用 iron 信号（time 列逐字节沿用官方 96.5146 票）。")
L.append("")
L.append("## 一、dev 判定（yardstick 3 折 689/688/688，协议与官方一致）")
L.append("")
L.append("| w | fold0 | fold1 | fold2 | min | mean |")
L.append("|---|---|---|---|---|---|")
for w in (0.02,0.04,0.06,0.08,0.10):
    g=[]
    for f in range(3):
        c=FL[f]-(FL[f].mean()-base[f].mean()); g.append(inc[f]-wm((1-w)*base[f]+w*c,yv[f]))
    L.append("| %.2f | %+.5f | %+.5f | %+.5f | %+.5f | %+.5f |"%(w,g[0],g[1],g[2],min(g),np.mean(g)))
L.append("")
L.append("incumbent 三折 WMAPE: "+", ".join("%.5f"%x for x in inc))
L.append("")
L.append("**最优 w=0.02 → min -0.00001 / mean +0.00001（有折为负）**")
L.append("")
L.append("## 二、与已有家族对比（同一 yardstick 口径）")
L.append("")
L.append("| 家族 | min | mean | 最优 w | 结论 |")
L.append("|---|---|---|---|---|")
L.append("| F2（FT 2seed, 300ep, d64/l3） | +0.00002 | +0.00005 | 0.06 | 进解 |")
L.append("| F8（FT 8seed, 300ep） | +0.00001 | +0.00003 | 0.04 | 进解 |")
L.append("| FL（FT 8seed, 450ep, d96/l4） | -0.00001 | +0.00001 | 0.02 | 不进解 |")
L.append("")
L.append("三家族网格最优：w_F2=0.06 + w_F8=0.02，w_FL=0.00（min +0.00003 / mean +0.00006）")
L.append("")
L.append("## 三、结论")
L.append("- FT-L 放大容量/加长训练没有更好折间增益（出现负折）→ 不产生新票；")
L.append("- 最终提交仍用 求放过_tickets_20261005.zip 里的 DREAMFTX08（最强），并同时提交 DREAMFTT05 / DREAMFTT08。")
L.append("")
L.append("## 四、产物清单（本目录）")
for p in sorted(S.iterdir()):
    if p.name!='README_FTL.md':
        L.append("- %s  %d bytes  sha256 %s"%(p.name,p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest()[:32]))
(S/'README_FTL.md').write_text("\n".join(L),encoding='utf-8')
print("\n".join(L))

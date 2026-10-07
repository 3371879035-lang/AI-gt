# E235 pair-graph causal-depth 复盘（2026-10-05）

这条深化线只改变一个经过反思选择的机制：把固定 0.006 的 parent-relative log correction 改成每个目标从 fit-only 学习的 log_amp，softplus 后限制在 [0.002, 0.03]，并加幅度正则。结构语法、E235 exact parent、20-thread worker、10 个图/segment、外层标签隔离和四次失败停止规则均保持不变。

## 结果

| fold | inner 最佳 (iron,time) gain | outer (iron,time) gain | 决策 |
|---|---:|---:|---|
| dev0 | (-0.0026961,-0.0021332) | (-0.00248263,-0.00340485) | 4 次失败后 stop |
| dev1 | (-0.0006022,-0.0021766) | (-0.00319378,-0.00211308) | 4 次失败后 stop |
| dev2 | (-0.0010862,-0.0018051) | (-0.00402572,-0.00344096) | 4 次失败后 stop |

三折 outer 均双负，幅度学习没有恢复信号，反而把折内误差放大；状态为 `COMPLETED_RESEARCH_ONLY_NO_GATE`，无 ZIP、无官方成绩。父 capsule 三折 maxdiff=0，worker 不接收 outer/query 标签；FREEZE 明确 10×2=20。

## 反思决定

这和 0400 固定小幅 pair residual 的负结果合起来，排除了“只要调 correction 上限就能突破”的解释。更可能的根因是：E235 的提升来自训练轨迹/专家选择产生的稳定偏差，而在已冻结父预测上再拟合一个局部 pair residual 会把 inner 偶然关系带到 outer。学习幅度不是可泛化结构，继续扩大容量、换 seed、扫 epoch 或重跑 SUBSET 都没有证据支持。

这条 pair/residual 机制族停止。保留所有 checkpoint、optimizer、RNG、manifest、source/data hash 供审计和迁移；不生成候选 ZIP。后续若继续，只能换到训练侧的全新过程状态表示，并先证明它在 fit-only 3-fold 中有跨折稳定性，再占用 20 线程。

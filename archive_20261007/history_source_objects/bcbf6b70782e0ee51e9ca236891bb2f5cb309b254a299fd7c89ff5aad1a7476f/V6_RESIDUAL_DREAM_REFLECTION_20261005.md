# V6 residual Dream 反思（2026-10-05）

## 结果
V6 是在 V5 expert-token 分支上切换头机制的独立实验：仍使用 13 个 fit-local 专家、嵌套 OOF token、16 个有限结构语法、每段按内层双目标反馈更新策略；移除会把修正压为零的 confidence gate，使用 parent anchored 的有界双目标残差。

outer gains（父 WMAPE - 候选 WMAPE）:
- dev0: iron `+2.3094398787920634e-06`, time `-5.203900445581444e-06`
- dev1: iron `-4.542782794018929e-05`, time `-6.198888856801671e-05`
- dev2: iron `+3.562980708352731e-05`, time `+3.1808616419229385e-06`

只有 dev2 双目标同时为正；三折门未通过，不生成 ZIP，也不称为官方候选。GPU 运行完整结束，source SHA256 `e60aae07cda1c15f8efef4a691cc582d2105ce0c606f3fe7717da54708a3d824`，数据 SHA256 `bb67ba7d846f9f0cd8fb3930b02cdab968a2c7f022ff322d5d8fb2a1d9d28841`。

## 机制判断
V5 的 confidence gate 确实造成 identity collapse；V6 去掉 gate 后 dev0/dev2 能找到双目标正局部，但 dev1 出现明显双负，说明 token 表示和残差头有可利用信号，却依赖 outer split。当前策略在每折内做在线式 Dream 更新，尚未把已完成实验树作为独立 replay world 进行离线策略比较，因此还不是完整 Dream-RSI 闭环。

## 下一步
把 V5/V6 的 segment 记录冻结成 replay worlds，离线评估多种探索政策（双目标 worst-case、novelty、cost-aware、time-recovery），只用已发生节点，不对未见分支造分；由获胜 policy 生成下一轮结构调度，再做新的盲 outer 训练。这是改变 Dream 层的信息利用方式，不是继续扫残差幅度。
# 2026-10-04 新方法反思

本轮所有结果都来自 `D:\AI+钢铁4`，`D:\AI+钢铁3` 只作为只读证据。评估协议固定为 canonical dataset + 同折 W07 parent capsule；outer valid 标签只在预测封存后用于统计。候选必须在 dev0/dev1/dev2 三折同时降低 iron 和 time WMAPE。

## 已完成方法

1. `log_level_contrast_physical_basis`：把目标改为共享 level/contrast，并从 22 个输入构造过程比例，独立联合网络从头训练。三折均明显低于 W07，平均增益 `(iron,time)=(-0.01690012,-0.03204153)`。结论是 W07 的有效表示不能被这个小型独立重建替代；不是训练步数不足的证据。
2. `log_isotonic_parent_calibration`：训练折 OOF 输出上的双目标 log 单调校准。三折内层均拒绝，因而外层全部回退父模型。
3. `state_bias_group`：固定 `spout_no × total_press_diff` 四状态组，在组内学习双目标 log 偏差。只有 dev2 内门通过，dev0/dev1 拒绝；未形成外层候选。接受的 dev2 外层局部增益为 `(1.55e-6,1.58e-5)`，不足以跨折。
4. AI4 中已有 spout-only、固定 log-target affine、物理特征 consensus residual、无监督状态聚类等筛查，均未得到三折双向内门通过。

## 机制判断

W07 残差对单个输入特征的相关很低且跨折变号（最大绝对相关约 0.03–0.06）；全局校准、普通 residual、专家门控和简单状态偏置均无稳定双目标信号。因此继续改 lambda、seed、epoch、blend 或宽度属于重复调优，不能解释当前失败。更有价值的下一条必须处理训练/验证的协变量漂移或未观测过程状态，同时保留 W07 的主表示，并且要有内层可验证的双目标门。

## 当前交付结论

没有满足三折双目标门的模型，没有生成或授权提交 ZIP。已有结果和脚本全部留在 AI4，可作为下一条分布漂移/缺失状态方案的基线。

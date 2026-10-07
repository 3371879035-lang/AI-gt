# Dream-RSI × RRSI × 预测编码：下一阶段结构研究计划

更新时间：2026-09-29（Asia/Shanghai）

## 先给结论

下一阶段不再把“多跑几个 seed、改 epoch、改权重”当作探索。用户指定的两条主线保留为最高优先级，另加一条从历史失败中选出的正交结构线：

1. **Attention-PC**：低容量受限 Attention + 任务约束的层级预测编码状态推断；
2. **PC2**：无 Attention 的可靠度加权创新后验 + T2 任务锚点；
3. **Spout-Graph CT-SSM**：按合法有序开铁事件和小时炉况做双时间尺度连续衰减状态滤波。

三条线都只改 Time，Iron 逐字继承冻结父版本 `T2_6seed_ProductTime`。不使用 RL，不使用官方成绩训练，不读取测试标签，不租 GPU，不自动上传。

## 为什么选择这三条线

历史上真正带来明显变化的版本，改变的是目标表达、Time 状态/残差、Iron 外推或多种子聚合结构，而不是单纯扩大网络。旧 Attention 的 R21/R23/R24/R25b/R26/R34/R38 结果总体负或折间不稳定；Round41 的预测编码诊断虽然让输入能量下降，但 Time 外层 WMAPE 变差，而且当时的训练工件门禁没有通过。因此“能量下降”不是成功标准，PC 必须由比赛目标约束。

旧 B5PC、R17 inverse 和 Round41 energy-relaxation 不能原样重做。PC2 的实质变化是：用 T2 的 fold-local Time 预测作为任务锚点，用外层训练数据估计的可靠度和 Jacobian 做一次受限创新后验更新，再单独训练一个很小的 Time residual readout。输入重建只作诊断，不能主导选择。

第三条线不再给 T2 输出后面叠加一个普通残差，而是直接使用参考时刻之前合法的有序开铁事件和小时炉况，按不规则时间间隔维护快、慢两个状态，并可维护铁口局部恢复状态。这检验的是 T2 没有表达的事件动力学。

## 冻结与可复现要求

每个候选必须先建立独立快照目录，不允许读取持续增长的共享 `pool`。快照至少包含：

- 每个 T2/MDV2/专家成员预测文件及 SHA-256；
- outer/inner fold 索引及 SHA-256；
- 原始输入文件、特征配方、代码提交和依赖版本哈希；
- seed、`PYTHONHASHSEED=0`、线程数和确定性设置；
- 目标列来源声明和 cutoff 审计。

同一候选在两个全新目录冷跑，预测文件和导出 CSV 必须逐字节一致。历史结果若没有这种快照和冷跑证据，只能作为探索记录，不能作为正收益事实。

## 三条实验线

### A：Attention-PC

- 输入：T2 fold-local Time 锚点、六个 Time 专家预测及分歧统计、MDV2 Time 和当前 split 中合法可用的炉况分组摘要；不把原始全特征直接做 QK。当前 `synthetic_round2_v2` 的有序开铁事件映射先按审计结果视为 blocked，不能偷偷从行号或匿名 ID 猜事件顺序。
- 结构：宽度 8、单层 additive attention；只在专家 token 或四组合法状态 token 上做受限交互。
- PC：四组状态 `z_g` 与一个高层状态 `z_h`，固定 decoder；比较 `K=0` 与 `K=3` 状态更新。
- 输出：零初始化、幅度受限的 log-Time 修正，Iron 完全继承。
- 对照：同容量 no-PC residual、PC0、PC3；能量只能作诊断。

### B：PC2（无 Attention）

- 输入按当前 split 中合法的炉况、热状态、料负荷和操作字段四组摘要组织；事件字段只有在 Phase 0 通过 ID、时间和 cutoff 映射审计后才可启用，默认关闭。初始化来自 T2 Time 锚点和组统计。
- 每组用 fold-local 训练数据拟合低维 latent predictor、可靠度 `P_g` 和 Jacobian `J_g`。
- 单步后验：

  `s1 = s0 + K * sum(J_g^T P_g e_g)`，其中 `K` 由外层训练数据的正则化正规方程得到。

- 只比较 `K=0` 与 `K=1`，再接一个极小的 bounded Time residual readout；不做自由能量下降、不做动态停止、不学习可逃逸的精度矩阵。
- 对照：plain-average/no-reliability 和普通同容量 bounded residual。

### C：Spout-Graph CT-SSM（先过数据边界审计）

- 合法输入：只有在匿名样本与 `tap_history_train.csv`、`operation_hourly.csv` 能建立逐行、逐时刻且可审计的映射时，才使用参考时刻之前可见的记录；当前铁次的结束时间、铁量、时长和未来记录全部禁止。当前 `synthetic_round2_v2` 已有事件源审计阻塞记录，因此默认先不运行这条线。
- 状态：炉级快状态（约 30–180 分钟）、慢状态（约 6–24 小时）以及铁口局部恢复状态。
- 转移：按真实 `Δt` 做固定正时间常数的连续衰减；铁口切换和合法事件边作为 mark/reset。
- decoder 输出 Time 和 rate，Iron 仍按父版本的目标列继承规则计算。
- 消融顺序：global dual decay → 加 spout state → 加 transition edge；不一开始叠加 Attention、mixture 或大 GRU。

如果 Phase 0 确认事件映射仍然 blocked，C 线自动降级为**当前合法炉况字段上的低秩双状态 log-Time state-space residual**：保留连续衰减和独立样本初始化，但去掉所有事件/铁口标记。这样仍是新结构，不会把违规或不可复现的事件顺序混进候选。

## 真正的 Dream-RSI/RRSI 闭环

旧 runner 更接近“固定轮次脚本”，还没有完整做到“策略根据反馈改变下一项结构假设”。这一阶段的控制层必须做到：

1. 每个 proposal 先登记可证伪假设、预期可观测量、唯一主结构编辑、成本和停止条件；
2. 运行后读取真实的 parent-exact delta、最差折、train-to-outer gap、曲线、PC 能量变化和冷跑哈希；
3. 将反馈写回同一 discovery tree，分开标记稳定正向、混合、负向、协议阻塞和不可复现；
4. 只从已发生的树 replay；未运行的分支分数保持 `null`，绝不猜测；
5. policy 根据失败原因选择下一项结构编辑，例如“能量降而 Time 不降”时减少能量权重或切换到后验更新，而不是继续增加迭代步数；
6. 同一结构族连续两轮 exact delta 非正就 pivot，Attention-PC 和 PC2 保留独立预算；不能把只改 seed/epoch/阈值包装成新探索。

## 训练与晋级顺序

### Phase 0：先建快照和对照

冻结 T2 父版本，生成各成员预测和 fold-local inner-OOF；完成 manifest、源文件哈希和双冷跑基线。此阶段不产生新提交包。

### Phase 1：两条 PC 主线并行

对 Attention-PC 和 PC2 各跑 matched controls（parent/no-PC/PC0/PC3 或 K0/K1），固定三折和两组配对 seed。先看 exact Time delta 和外层 gap，再看能量与曲线。

### Phase 2：按反馈变异

只有当结构本身给出可重复正向信号，Dream policy 才允许改变一个轴（状态更新、decoder、Attention token 分组或残差上限）。连续两轮非正立即 pivot。

### Phase 3：正交 CT-SSM

在 PC 线没有可靠正向或资源空闲时运行 C 线；如果 PC 线有稳定正向，C 线仍保留至少一个独立结构实验，避免把局部最优误认为结论。

### Phase 4：确认与打包

晋级至少要求：三折 exact Time 平均超过预注册噪声阈值、没有明显恶化折、配对 seed 方向一致、train-to-outer gap 不超过 0.0025（超出必须有明确解释）、两次冷跑结果完全一致、Iron 逐字继承、322 行有限正值且 CSV/ZIP 哈希门禁通过。未满足者只保存诊断，不生成“可提交”措辞。

## 预期输出

每一轮输出四类文件：`proposal.json`、`feedback.json`、`curve/`、`snapshot_manifest.json`。只有通过所有门禁的候选才输出 `*_322_submission.zip`。本计划本身不是成绩承诺；在新候选完成并通过重放前，不报告新分数。

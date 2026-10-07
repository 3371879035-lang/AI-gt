# 训练侧新双目标结构提案：CTES/DPSR-v1

## 目的

当前四条 parent-residual/pair 线已经在 E235 真实父上失败。下一条线不能再向父预测上加一个后处理残差，也不能扫 seed、幅度、epoch 或旧 SUBSET。提议训练一个直接输出 iron/time 的双目标模型，让过程状态表示和两个目标头在 fit-only 数据上共同适配。

## 结构

`CTES/DPSR`（Cross-Target Expert-State Reparameterization）保留 E235 的本地、fit-only 专家表示作为输入来源，但不读取部署测试权重或外部预训练权重。由于 E235 专家的隐藏宽度和深度不同，第一实现使用可审计的专家输出 token，而不是强行拼接异构隐藏层：

1. 每个 outer fold 先按 E235 冻结配方在 outer-train 内重建专家，并保存隐藏表示与输出；每个专家的 fit/query 范围、源文件和 checkpoint hash 必须验收。
2. 每个样本产生 13 个 E235 time-expert log 输出 token，并加入同一 fit-only 配方重建的 iron parent token、专家离散类型嵌入、专家分歧/尺度统计；这些是输入表示，不是要相加到父输出上的残差。
3. 一个新训练的 bottleneck/attention pooling 得到 `z_process`（8 或 16 维）。`z_process` 是共享过程状态，不是父预测残差。iron/time 各有一个目标 query 和小型 FiLM 适配器，直接预测正值 `exp(log_center_t + head_t(z_process, query_t))`。
4. 双目标共同训练：标准化的两目标 MAE 为主损失；共享状态只加入固定很小的正则（`||z_process||²` 与目标头的零均值约束），不把 outer/query 分数放入 reward。
5. 初始化时保留 E235 直接输出的 exact parent checkpoint 作为 anchor；新 head 在 fit-only 上训练，训练的是整条预测路径而非 `parent + residual` 后处理。anchor 只用于初始化和匹配控制，不能替代候选训练。

## Dream/GRPO 调度

有限 grammar 只改变结构类别，不改变数据、优化器、seed、宽度菜单：

- shared bottleneck 维度 8/16；
- `FiLM` 或低秩双目标 query；
- 是否加入一个共享状态到两个 head 的线性兼容项。

每个结构在 FIT-A 训练，在 FIT-B 评分。研究策略按组相对双目标 WMAPE 更新 categorical logits，并把每段决定写入下一段 dispatch：`deepen`（同结构从真实 checkpoint 续训）、`branch`（切换尚未试过的结构类别）、`stop`（失败证据足够）。未知结构不造分。

## 训练和门控

- 每个 worker 2 Torch/BLAS 线程，10 workers，实际并发固定 20 CPU 线程。
- worker 只接收 outer-train 的 `X,y`、外部输入 `X`、父预测和冻结索引；outer-valid 标签仅在 worker 退出后由独立 scorer 加载。
- 先跑一个短但完整的 FIT-A/B 结构组；如果某结构在两个连续完整段双目标都不改善，停止该结构并分支；累计 4 个完整失败结构后更换方法族，而不是继续堆容量。
- 只有三折 outer 的 iron、time 同时严格正增益且 matched-control variability 通过，才允许 full-fit；未过门不导出 ZIP。

## 失败解释边界

若 CTES/DPSR 失败，只能结论为“E235 专家输出上的共同过程状态重参数化没有跨折迁移”，不能据此排除所有过程状态表示。若成功，也必须独立复现 exact source/checkpoint/hash 后再考虑部署；本提案不使用官方成绩、历史逐行测试预测、测试标签或外部模型。

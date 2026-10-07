# strict_program_dream_v12

这是给后续 runner 使用的验收模块，不是已完成训练，也没有启动任何训练进程。

它修复了 V9/V10 的三个核心问题：

1. **可训练控制器**：每个 dev/world 各自拥有 pairwise supervised ranker。只有同一 world 已完成、三 inner fold 完整 OOF 的真实记录才能更新；保存 `coefficient_prior/post`、Adam 状态、更新步数、历史和 sampler RNG before/after。不同 dev 的奖励不能混入。
2. **新特征空间和新 head 同时生成**：控制器提议表达式 DAG（最多 8 节点、深度 3），节点支持 unary/binary 操作；head 的 width/depth/kind/activation 也属于搜索状态，因而不是固定特征顺序加一个固定网络。`FeatureDAG` 的裁剪、均值、标准差只从 FIT 训练段得到，再作用于该段 hold/query。
3. **真正可验收的 OOF 合同**：每个候选必须有 3 个完整 inner holdout，parent 必须是同一 FIT fold 的本地来源；utility 是两个 WMAPE 的平衡改进。query 仅有 `query_x`，`query_labels` 必须为 null，禁止 outer/query truth 进入控制器。

“Dream”在这里是有限 grammar 上的模型学习 ranker + DAG 演化；表达式语法和操作集合仍是人写的，不宣称训练模型能任意发明 Python 源码或完整 Dream-RSI。`minimum_group=10`，10 workers×2 CPU threads 才满足本线 20-thread 约束。先通过 `static_audit.py` 和真实 capsule 审核，再启动 runner；本提交没有 candidate ZIP。

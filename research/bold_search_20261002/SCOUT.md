# 2026-10-02 联网算法核验与结构选择

任务边界：只读现有研究记录，不访问钢铁1/钢铁2，不下载外部权重或训练数据，不查询隐藏标签。这里的文献成绩不是高炉成绩，不承诺任一算法必提升。

## 已核验的第一优先路线：TabM 的共享多成员结构

[ICLR 2025 正式论文](https://proceedings.iclr.cc/paper_files/paper/2025/hash/c1ba41c694834aeef91ae161711d4939-Abstract-Conference.html)、[作者实现与关键细节](https://github.com/yandex-research/tabm)、[实际源码](https://raw.githubusercontent.com/yandex-research/tabm/main/tabm.py)。

改变归纳偏置：多个成员同时训练，主权重共享，成员在首个线性层之前形成不同输入表示，每成员分别受真值监督；推理才平均。共享参数对成员进行约束，目标是兼顾非线性容量和学习误差分散。这不同于已有独立六种子模型的事后平均、专家门控，也不同于参考样本 Attention。

关键实施：不能先平均预测再计算训练损失；必须 mean(loss(member_i))。不能把相同输入通过相同共享网络之后才复制成多个成员，这会失去前端多样性。官方数值嵌入思路可借鉴，只在 FIT 建分位点。所有权重自训练。

当前实现 tabm_model.py 是独立精简借鉴，非论文逐项复现。四个实质起点：单成员同配方控制；共享多成员；共享多成员加 FIT 分段表示；共享多成员加自己的预测 Time 的联合 log 坐标解码。没有引用 T2 的输出或训练权重。6项小数组工程检查已过，不是赛题训练或收益证据。

过拟合核对：比较同划分单成员和多成员的真正查询分；记录成员预测分散、训练到 selection 的差距；selection 只选冻结 epoch，禁止进 optimizer。先冻结再 outer refit。不要因为成员数多或者训练分高直接推广。CPU PyTorch 可执行，具体运行成本要由真实首批测量决定。

## 第二条独立路线：Recursive Feature Machines 学习旋转距离

[作者原实现](https://github.com/aradha/recursive_feature_machines)、[扩展作者的明确算法](https://github.com/dmbeaglehole/xRFM/blob/main/ALGORITHM.md)。原实现明确支持 CPU regression。

结构变化：交替核回归与预测梯度外积 AGOP，学习满矩阵 PSD 特征度量，再核拟合。它可以发现由多个字段合成的敏感方向；与已试各字段长度尺度/边际似然 GP 不同。它也不同于 B013 一次性的 PCA/残差矩监督投影：这里不断由当前核函数的训练梯度更新整个度量。

建议做 isotropic kernel → full-metric RFM 一个真实更新 → 多更新的机制对照，不拿 bandwidth/seed 轮换充创新。可选择平滑 Gaussian 来避免零距离 Laplace 梯度细节，或明确零自核梯度。批处理梯度计算，禁止分配 n×n×d 常驻巨大张量。2754×2754 float64 单核矩阵约61MB，分解和额外工作区需另计，先 measured cost 再扩并行。

过拟合与隔离：度量、宽度、标准化全部只 FIT；inner 标签只选择更新次数，outer 不进入学习。保留 same-bandwidth isotropic 父版本，报告满矩阵更新带来的真实局部父子差，别把换 kernel 全部归因于 RFM。核解可以拟合噪声，不能只看 training 下降。若一更新正且多更新负，保留已验证机制而停止重复迭代。

## 备选第三条：GrowNet 的逐层弱网络与全局纠正

[作者原实现](https://github.com/sbadirli/GrowNet)、[原论文](https://arxiv.org/abs/2002.07971)。新网络拟合当前集合的错误，并以全局纠正步骤联合更新旧弱网络，改变优化路径和逐阶段结构增长。它不同于单次固定残差网络或简单加深 Attention。需要先对照无全局纠正版本，停止阶段由 inner 选择；使用官方训练真值，禁止用 outer 残差生长。适合本地小型浅网络，但属于备选，因为已有残差线较多，需严格核对是否重演失败机制。

## 不建议作为今晚默认主线

原样重开 retrieval Attention：context_dream_20261001/REPORT.txt 已记录 ICL_Global 对本地 T2 -1.056029、ICL_Retrieval -1.101881，不能因换论文名字复跑同机制。GRANDE 的梯度树有实际不同优化路径，但作者当前示例大规模树集合并推荐 GPU，今晚需要额外 CPU 实测，不优先于轻量共享多成员与22维核度量。其[官方实现](https://github.com/s-marton/GRANDE)是硬轴对齐树，不能错误说成斜树或纯软树。

文献搜索和历史核对完成；实际 full experiment 与候选导出由本任务控制器决定。本文件不含任何行级数据或训练标签。

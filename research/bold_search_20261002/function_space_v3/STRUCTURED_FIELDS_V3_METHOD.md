# 字段分解与局部成对 Attention

本轮直接读取上一阶段真实曲线：GrowNet dev0 stagewise 的训练分由96.462升至96.946，selection由95.974降至95.574；WMAPE corrective 训练升至97.237，selection降至95.272，gap达1.965。每阶段确实执行，旧弱网络确实改变；失败是开发查询退化，不能据此继续扫层数或 seed。

文献已核验 [Neural Additive Models / NeurIPS 2021](https://papers.neurips.cc/paper/2021/hash/251bd0442dfcc53b5a761e050f8022b8-Abstract.html) 与 [作者 FT-Transformer 实现](https://github.com/yandex-research/rtdl-revisiting-models)。NODE [作者实现](https://github.com/Qwicen/node)明确 CPU 较慢，未默认选择它。本文件只借鉴归纳偏置，不冒称完整复现。

新结构从真值训练独立双目标，没有GP/T2输入。每字段有自己的数值函数与token，主项只读一个字段。交互只允许一小组FIT筛选的字段对，每pair module只读两token，所有pair共享Attention参数，再求和。目标独立图只允许该目标自己的6个FIT边。可选联合log坐标只用FIT统计确定常数，推理解码只读自己的预测Time。

此结构与旧失败张量Attention不同：旧全字段Attention后再计算低秩多项式乘积，会产生全字段联合表示；本次pair不见第三字段，latent函数分解显式封顶二阶。最终exp正值链接可能在物理输出中产生高阶混合导数，不能称整个物理函数严格二阶。与旧FIT筛选二维Spline表面不同：本次共享小型非多项式Attention函数，同一网络学习多个pair，不为每pair提供独立64格曲面。加性主项仍是必要control，不宣称NAM本身从未尝试。全字段FT式共享参数control与同输入局部pair对照，用于隔离“改变交互图”效应。

FIT ridge径向基函数给主项合法起点，后续各字段独立非线性修正与pair模型联合学习；没有读取selection生成起点或挑图。所有标准化、分位点、pair筛选、坐标系仅本次FIT。图的算法/预算在评估前冻结，outer refit可用扩大后的合法FIT重建其训练参数与具体边，绝不读outer目标。selection只挑epoch，fixed完全不读selection。结果是历史重用开发诊断，不是独立泛化证据。

推荐真实controls：S_additive_control与S_global_ft_control。结构alternatives：shared_sparse_pair、target_sparse_pair、joint_target_sparse_pair。单线程、小参数预算，max120 epochs。不因训练分、Attention能量或边发生变化就推广；必须比匹配同fold真控制与T2的查询分。这里未启动实际赛题训练。

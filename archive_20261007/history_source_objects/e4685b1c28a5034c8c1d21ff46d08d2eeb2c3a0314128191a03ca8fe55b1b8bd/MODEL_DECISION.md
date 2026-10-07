# 自主结构决策：独立 raw-Time 多跳图扩散，停止围父残差小改

最新选择为 **screened_multihop_labels vs onehop_raw_labels** 的固定有限训练，科学源 graph_diffusion.py，21项 generated 科学合同已实际通过。当前官方fit/目标解码/checkpoint load都是0；不是训练完成或候选。此前单纯诊断优先的决定保存在 MODEL_DIAGNOSTIC_DECISION_V1.md，本决定替代它的优先级。几何诊断可以一次复用，**不作为这个新结构进入训练的前置等待条件**。

我接受用户的研究目标判断：当前长期微小、未转移的父残差路线没有显示能达第一的证据，没必要先证明数学噪声极限才承担新的结构风险。最新episodic真实控制4.954190/处理4.955274分钟，锁12dev1又劣父4.711317→4.733349；当前recipe STOP，继续seed/lr/clock救它不符合目标。源码/VJP/冷加载已证明这些配方实际学过；这是研究路线取舍，不是宣称所有父机制或所有冷模型已穷尽。

我选择的结构假设是：当前一跳fit-label检索和强参数模型可能把局部测量扰动带到查询，feature空间中跨多个相邻样本的标签一致性提供一条不同的信息路径。这个假说不假定邻近标签必然平滑、不假定noise上限，也不预设新结构比W07好。原始raw-Time独立训练已多次失败，**独立本身不是创新点**；新干预是先对整个fit-only图的标签场进行多跳共同求解，再做严格inductive查询延拓。

具体函数：fit-only robust median/IQR/tanh处理数值字段、spout_no为名义onehot；全部22已绑定官方字段。固定16邻居、自调X距离带宽、symmetrized图W，D=diag(W1)、P=D^-1W。处理臂解 (2I−P)F=Y_Time，即最小化 (F−Y)^T D(F−Y)+F^T(D−W)F。control直接F=Y。二者同图、同查询权重、同prep、同fit行，只改变label field是否进行多跳扩散。查询权重仅连接该冻结fit图，输出加权F；不把B/outer/test的X或y用于图构造、预处理、label field或监督。处理臂等价于 .5 sum_m(.5P)^m Y，确实含多跳标签路径。固定screening1、k16，不搜维数/种子/epoch。

这不是完整作者算法复现；我参考的是图几何正则的一般动机，[Belkin/Niyogi/Sindhwani 2006原始论文](https://www.jmlr.org/papers/v7/belkin06a.html)，自行实现一个小的screened标签场。未下载或使用外部data/weights、未安装作者依赖。作者框架允许未标记数据，本实验为严格fit-only supervised图，不使用query/test的无标签数据。

实际历史覆盖已核：

* P9 median_memory.py与ROOT实际结果：mean/median7.640677/7.686265分钟，父4.989936；learnedmetric生成query-to-memory权重，然后直接聚合原labels或logistic-CDFmedian。无对全部fit标签场的screened多跳共同解。不能把“raw-label memory”或kernel类本身称首次。
* Hodge hodge_transport.py与ROOT实际结果：投影learned reciprocal edge responses为complete-anchor potential；servedcycle约25.87降1e-6分钟但inner6.232仍劣父。它投影**学到的pair响应场**，不在fitX邻接上解raw label denoising；不能只因为都叫graph就认定同机制，也不能假装Hodge没有实际做过。
* LocalRFM实际leaf线性/AGOP更新0.22分钟fit对8.2以上inner；不是该label diffusion解。完整19OOF/commonexclusion/D1、TabM、latent、NTK等真实训练仍归档，未重名。具体已读文件及来源hash写 GRAPH_COVERAGE_BINDINGS.json；未声称重读所有数学等价家族。
* 四旧researchroot的*.py targeted检索 screened-laplacian/label-propagation/harmonic-regression/graph-diffusion没有发现已实现的此处图标签解。唯一diffusion文字命中queue_observation_clamped_pc.py是observation-clamped neural joint-statePC论文叙述；已亲读该queue定义，不是此图。文本absence不是全局数学novelty证明。

最小且能改变真实训练决策的预算：先dev0两arm各selection→ownrefit，共4实际fit、处理臂2 sparse solves、无optimizer/epoch；内层labels只在完成后的单个报告计算，不选stage、参数或停止时钟。Iron使用匹配合法父原预测，Time独立替换，父Time不进入fit、起点或memory。source接受query_ids且拒与fit_ids重合，所有B labels完全不在图/supervision中。fit_self_eval仅有显式诊断权限，其F合法含自身fit标签及间接路径，**绝不叫honestLOO**。

训练完成后：若处理不胜同图control，停止多跳假说的此fixedrecipe；若胜control却仍劣W07，不创建候选、停止弱起点替换，不用弱control胜利来合理化票或加clock。只有dev0同时胜control与强W07才触发一次原固定源dev1复核，共额外4fits；dev1仍是已复用dev，不称独立留出。两fold都胜才允许模型向root提出下一资格检查，不能自动fullfit/outer评分/ZIP/提交。数值solver相对残差1e-9门槛先验固定，失败工程证据单独留存。

预期失效方式明确：原始距离可能无条件信息，图平滑可能抹去真实不同炉况；高维邻接可能错误；convex label mixture无法超出fit Time范围，尾部/外推可能受限；平方图监督与MAE目标可能不同。这些限制是结构试验会承担的风险，不是事前收益证明。若一次固定试验失败，模型需选择新的信息路径或起点，不能继续λ/k/bandwidth扫描。

已隔离的统计差异和缺口：适应vs未适应同图干预、固定clock12 transfer、真实更新/保存/serving完成；父origin确有same-row描述性变化但纯size/membership/prep/calibration尚未隔离，官方与local迁移未知。新raw-Time源从fit API删除parent/residualorigin路径，因此这次结果不被OOF→currentfit父误差迁移混杂；仍不能从它的失败反证父上限。已有geometry/origin敏感性source可并行一次取旁证，但不调alpha、无alternateTR-OOF_B score/reward。

Root下一动作是亲读本graph science和generated证据，给既有有限worker壳加小adapter，新增仅row/provenance/state/counter接口检查，不重审4680项。不执行官方数值直到ROOT gate。unknownworker RAM估计与native1/5.9admission/5runtimeGiB/20of22动态cap沿用；无他人进程、旧目录、Git或自动化改动。适当训练预算现在优先于证明父极限和无限诊断。

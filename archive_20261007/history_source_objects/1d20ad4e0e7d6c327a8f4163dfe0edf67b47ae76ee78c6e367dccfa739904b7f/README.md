# 状态：诊断与数值原型完成，等待root亲审

没有修改B08任何冻结源码/snapshot，没有正式任务或daemon。当前不是worker模型，也没有selection→refit或cold-load新机制凭证，不能直接宣布新机制正式训练完成。仅在真实selection_train上执行第一批/第一epoch审计与每固定控制两次数值更新；query标签未参与。

## 真实负证据

ADAM_FIRST_UPDATE_AGGREGATE.json一次性读取已完成六个B08结果及全曲线并绑定哈希。F2 cross vs W07分差dev0=-.199573、dev1=-.743553，fit Time WMAPE=.039350/.051155；F1 block=-.040640/-.020423；F0 frozen13=-.017778/+.001755。这个Adam配方拒绝，不扫学习率/rank/seed。

审计来源是root冻结snapshot 329f8a483b8a54e5fbde，完整snapshot hash 329f8a483b8a54e5fbde8d6fc7e1d5782a075fb207954bf190fed3b317c5bd00。common_exp_decoder.py SHA256 fcfbd9372f02ef97d87c00f70b33ebfb9a0e2317fc76ab47e6e9eee798d31593。

## 第一批不是初始化函数坏了

dev0/dev1原函数迁移最大误差仅.00002053/.00002113，初始化fit风险.033351/.034980。真实cross Adam第一128行更新后，完整fit风险跳到.216961/.171624，第一epoch精确复现.093518/.074293；第一batch自身风险也从.036641/.034492跳到.218969/.189004。

Adam第一步每坐标约.0003，实际Time函数MAE却达27.44/21.64，RMS36.03/28.38；Δlogit每分支std均值.259/.212。相对假设坐标不相关的参数步方差，实际隐藏协方差放大16.15/13.12倍。2944维共同hidden协方差有效rank10.29/10.24，前20轴承载95.13%/95.20%方差。这个有效rank是谱熵/平方和统计，不是只有10个非零轴；相对最大特征值1e-8阈值仍约236个正轴。未正则协方差因p>n且居中必然奇异，报告的约1e8条件数仅为截断正谱，不能冒称完整参数Hessian条件数。

首步与完整fit梯度dot仍负，参数方向一阶能够下降，但有限函数位移过冲。梯度norm1.44/1.13低于clip5，裁剪未触发。线性化Time位移RMS33.75/26.88已经很大，exp非线性进一步造成MAE4.36/2.86的线性化偏差；因此主要是相关坐标累积的大功能步，不能只说exp溢出或梯度方向相反。

## 一个不同的数值学习机制

fit_metric_update.py不再使用Adam对每坐标做独立缩放。使用当前fit真实完整Time绝对风险+同decoder位移正则的全fit梯度，在各分支允许的完整hidden+bias坐标上，用`inverse(I+A.T@A/n)`预条件化。按维度选择等价primal/dual Cholesky，保留全部hidden，不做PCA或rank阈值。该矩阵是经验log-feature协方差度量，不声称精确Fisher、物理输出Jacobian度量或Newton Hessian。

每次proposal从fraction1开始，只有实际完整raw fit风险不增加且总目标满足Armijo才接受，失败时仅根据同fit目标折半。query标签与输入均不参与该规则。没有以开发集调步长，也没有执行学习率扫描。完整原13非线性初态、旧参数迁移、固定组合系数和冻结身体均保留；off-diagonal mask不变。

历史覆盖审计承认pressure_lad_child早已用低维凸IRLS/backtracking，warm_convex_readout早已用成员LAD/ADMM，B06早已用ridge/LAD初始化，故接受规则或预条件化本身不是新算法宣称。当前组合把这个机制用于完整多指数函数与全部2944隐藏几何，区别于已审核的Adam/prediction coupling、凸成员物理delta及压缩物理线性配方。

## 仅fit的实际功能诊断

FIT_METRIC_PROTOTYPE_AGGREGATE.json保存三固定控制×两fold×两步，每步均非零接受：

|固定控制|dev0两步后fit WMAPE|dev1两步后fit WMAPE|
|---|---:|---:|
|原完整函数初态|.033351|.034980|
|block完整协方差度量+实际接受|.033101|.034690|
|cross单位度量+同样实际接受|.033291|.034911|
|cross完整协方差度量+实际接受|.032647|.034172|

Cross单位度量每步需9–11次完整fit风险试探，接受fraction约1/256–1/1024；协方差度量的首步fraction1，次步fraction.5，分别1/2次试探。此对照说明改变学习几何产生不同的方向与功能效率，不只是把Adam学习率写小。总实际原型2.03秒，4项数值工程测试PASS。它只修复所见fit数字失稳，不能证明泛化，也不能证明cross应优于block、冻结13或完整19W07。

Root若审核认可，应下一步另写独立worker模块并验证selection→refit、正epoch非零更新、stage自身度量重建、模型冷加载逐位一致。机制controls建议保留cross单位度量+接受（接受/批方式控制）、cross协方差+接受（预条件贡献）、block协方差+接受（连接结构控制）。原B08 Adam结果保留为失败参考，不重复扫参数。

初态是合法阶段自训13份，绝不冒称19；不是label-free表示。query标签只可用于未来inner epoch选择；outer标签不得训练。新机制若只是fit继续下降、query仍负，应按真实机制证据停止，不用单调fit曲线宣称科研成功。

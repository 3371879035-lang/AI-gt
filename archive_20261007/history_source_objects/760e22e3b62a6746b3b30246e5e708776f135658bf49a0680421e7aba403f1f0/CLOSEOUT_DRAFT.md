# 钢铁2研究收尾草稿（待20:00最终停止）

官方历史最高96.513仅归档，本次没有新的官方成绩或完成全量训练的新提交候选。

已完成34种结构配置、105组配置×种子×开发fold评估，另有7项教师/表示准备。两项历史确认任务因未能在19:30前启动而取消，不能算作失败模型或完成评估。

最后值得保留的方向是：继承当前训练子集实际学到的专家通道函数，冻结原参数，再学习通道之间的低秩双线性交互。它改变了函数内部结构，区别于在原始字段或专家预测差异上再拟合一个残差网络。

|C063种子|dev0分差|dev1分差|dev2分差|均值|
|---|---:|---:|---:|---:|
|261001|+0.000374|+0.001215|+0.001712|+0.001100|
|261002|+0.000318|+0.001140|+0.001167|+0.000875|

六项比较都对应相同划分、同recipe的真实W07父。合计平均仅+0.000988分，开发集重复使用，没有证明官方成绩会提高。Attention内部耦合平均+0.000182、Attention联合PC平均+0.000159，同样量级很小。

此前的主要失败证据是：训练误差下降而内部选择误差上升；PC能量下降和目标移动真实存在，但没有转化为稳定比赛指标收益。改变点估计为类别分布、联合密度或专家函数差异仍未解决这一点。不能据此断言Attention/PC永远无效，也不能继续把加深、加epoch、换seed称为结构探索。

本轮计算成本也有问题：把完整嵌套W07确认教师重建放在后段，实际耗时55分58秒；准备到19:30:05才完成，比新训练截止晚约5秒。另有约10分钟因确认seed的历史前缀处理错误而排队。调度已修并有测试，但错过确认窗口是本次安排的实际缺陷。没有以此为理由延长授权时间。

已核对确认教师：2065训练行、689历史确认行；各自内部selection/OOF/校准排除查询行。冻结确认任务的输入哈希和warm权重范围也已审计，不过没有执行拟合，所以确认收益仍未知。历史confirmation以前使用过，不是全新未触碰留出。

Dream-RSI/RRSI在这里的实际边界：Codex读取反馈，编写不同机制并冻结；程序对已观察前缀做策略变异、回放、排序和停滞约束。有限策略语法及人工源码不等于完整论文系统或任意自主写代码。后续反馈seed保留为独立确认事件，不能把后来结果追溯平均进原探索节点。

41项工程测试通过，涵盖查询隔离、真实联合推理梯度、原专家冻结、零输出保留父函数、保存加载和确认事件调度。这些检查不能代替效果验证或赛事方合规认定。未使用官方回执拟合、外部数据/权重、部署全量权重验证、虚构时间、逐行修正、RL、收费API或云GPU。

后续若另获授权，优先完成已经冻结的C063历史确认，不能先读取确认标签再改配方；若仍只有微小或不一致收益，转向能改变函数信息来源的结构，而不是放大输出或继续种子扫。确认合同已保留，下一次不必再次花一小时重建。

本地交付：完整结果、曲线、冻结源码和缓存留在本研究目录；LOCAL_ONLY证据ZIP不是比赛提交包。原96.513提交件保留原字节，不能将它标成这次新模型。GitHub仅保存源码与精简聚合证据，无原始数据或行级标签/预测。

|配置|评估数|实际本地父平均分差|
|---|---:|---:|
|S2_C025_AttentionFreezeEnergyReadout|3|-0.430700|
|S2_C026_PCFreezeEnergyReadout|3|-0.616492|
|S2_C027_AttentionFreezeEncoderTargetHeads|3|-0.449543|
|S2_C028_PCFreezeEncoderTargetHeads|3|-0.611846|
|S2_C029_SplineResidualControl|3|-0.000876|
|S2_C030_OrthogonalCrossResidual|3|+0.000000|
|S2_C031_JointNeighborhoodResidual|3|+0.000047|
|S2_C032_NominalSpoutNeighborhoodResidual|3|-0.001743|
|S2_C033_DenoisedAttentionAnchorPC|3|-0.002366|
|S2_C034_DenoisedIndependentAnchorPC|3|+0.000000|
|S2_C035_SharedJointResidualFactor|3|+0.000137|
|S2_C036_CommonPlusContrastResidual|3|+0.000254|
|S2_C037_ConditionalStudentTResidual|3|-0.001788|
|S2_C038_PhysicalLADNeuralControl|3|-0.002521|
|S2_C039_CrossfitFieldSensitivity|3|+0.000000|
|S2_C040_RawResidualTreeControl|3|+0.000000|
|S2_C041_DirectAdditiveSplineControl|3|+0.000000|
|S2_C042_DirectLowRankSplinePairs|3|+0.000337|
|S2_C043_AttentionGatedSplinePairs|3|-0.007318|
|S2_C044_AttentionJointDensityPC|3|-0.002474|
|S2_C045_IndependentJointDensityPC|3|-0.000390|
|S2_C046_AttentionJointDensityMedian|3|-0.000478|
|S2_C050_W07AttentionUnrolledTargetPC|3|-0.000221|
|S2_C051_W07IndependentUnrolledTargetPC|3|-0.000022|
|S2_C052_W07AttentionAmortizedLADControl|3|-0.000269|
|S2_C053_W07TimeSeverityDistribution|3|-0.003492|
|S2_C054_W07OrdinalCDFDistribution|3|-0.003079|
|S2_C055_W07JointTargetCategories|3|-0.000766|
|S2_C059_FunctionalAttentionJointPC|3|-0.000475|
|S2_C060_FunctionalIndependentJointPC|3|-0.000278|
|S2_C061_FunctionalAmortizedControl|3|-0.000682|
|S2_C062_WarmChannelAttention|3|+0.000182|
|S2_C063_WarmChannelBilinear|6|+0.000988|
|S2_C064_WarmChannelAttentionPC|3|+0.000159|

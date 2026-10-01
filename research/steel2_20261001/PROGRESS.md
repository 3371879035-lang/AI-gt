# 钢铁2：2026年10月1日研究记录

状态：进行中，截止北京时间20:00

官方最高96.513只归档。以下均是重复开发划分的同fold本地比较，不能替换官方成绩。

|实验|三折完成|相对本地T2平均分差|相对本地W07b平均分差|
|---|---|---:|---:|
|S2_C025_AttentionFreezeEnergyReadout|是|-0.430700|-0.438223|
|S2_C026_PCFreezeEnergyReadout|是|-0.616492|-0.624014|
|S2_C027_AttentionFreezeEncoderTargetHeads|是|-0.449543|-0.457066|
|S2_C028_PCFreezeEncoderTargetHeads|是|-0.611846|-0.619368|
|S2_C029_SplineResidualControl|是|-0.000876|-0.008398|
|S2_C030_OrthogonalCrossResidual|是|+0.000000|-0.007522|
|S2_C031_JointNeighborhoodResidual|是|+0.000047|-0.007475|
|S2_C032_NominalSpoutNeighborhoodResidual|是|-0.001743|-0.009265|
|S2_C033_DenoisedAttentionAnchorPC|是|-0.002366|-0.009889|
|S2_C034_DenoisedIndependentAnchorPC|是|+0.000000|-0.007522|
|S2_C035_SharedJointResidualFactor|是|+0.000137|-0.007385|
|S2_C036_CommonPlusContrastResidual|是|+0.000254|-0.007268|

真实队列状态：{"queued": 0, "running": 0, "completed": 12, "failed": 0, "cancelled": 0}

首轮发现：冻结后K3相对同权重K0有局部收益，但完整函数压缩仍有较大的父模型差距；因此转为保留父预测起点、从官方训练输入重建中学习特征，再进行残差PC。加性/少量正交交互残差没有可靠收益，转为联合邻域及名义铁口条件函数。

本地验证使用复制后的嵌套父产物；全部改动、模型与曲线保存在本目录。测试通过只证明工程边界，不代表科学增益或官方认可。

候选尚需冻结配置后额外确认和全量合法重训，不能把折模型直接用于竞赛测试。没有新验证候选时保留96.513部署包，不伪造新提交件。

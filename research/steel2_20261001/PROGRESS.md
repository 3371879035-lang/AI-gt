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
|S2_C037_ConditionalStudentTResidual|是|-0.001788|-0.009310|
|S2_C038_PhysicalLADNeuralControl|是|-0.002521|-0.010044|
|S2_C039_CrossfitFieldSensitivity|是|+0.000000|-0.007522|
|S2_C040_RawResidualTreeControl|是|+0.000000|-0.007522|
|S2_C041_DirectAdditiveSplineControl|是|+0.000000|-0.007522|
|S2_C042_DirectLowRankSplinePairs|是|+0.000337|-0.007185|
|S2_C043_AttentionGatedSplinePairs|是|-0.007318|-0.014840|
|S2_C044_AttentionJointDensityPC|是|-0.002474|-0.009996|
|S2_C045_IndependentJointDensityPC|是|-0.000390|-0.007912|
|S2_C046_AttentionJointDensityMedian|是|-0.000478|-0.008000|

真实队列状态：{"queued": 0, "running": 3, "completed": 22, "failed": 0, "cancelled": 0}

首轮发现：冻结后K3相对同权重K0有局部收益，但完整函数压缩仍有较大的父模型差距；因此转为保留父预测起点、从官方训练输入重建中学习特征，再进行残差PC。加性/少量正交交互残差没有可靠收益，转为联合邻域及名义铁口条件函数。

本地验证使用复制后的嵌套父产物；全部改动、模型与曲线保存在本目录。测试通过只证明工程边界，不代表科学增益或官方认可。

B05进一步显示条件中心/尺度监督的训练-选择差距，以及真实辅助函数敏感度未被残差树利用。已据此切换B06直接平滑时长函数、所有字段低秩交互和Attention门控交互，不继续已失败配方参数轮换。最新因果记录见B05_FEEDBACK_REVIEW.json，实际训练状态见SNAPSHOT.json。

B06交互函数能降低训练误差，开发选择仍未形成稳定收益。B07改为直接监督联合目标密度能量，并比较Attention/独立编码的联合latent-target PC与边缘中位数读出；最新因果记录见B06_FEEDBACK_REVIEW.json。训练内参考噪声只作密度估计，没有外部数据或新增观测标签。

B07联合密度监督的能量与目标确实运动，但三个配置九fold没有可靠收益。B08转为重建缺失的折内W07训练OOF/内部selection教师，三个任务是父模型准备，不是新候选效果。旧W07外层参考仍是合法比较，但不足以支持W07子模型拟合；每次拟合子集内重新构建19成员与校准，禁止旧全量产物替代。最新原因见B07_FEEDBACK_REVIEW.json及proposals/B08_missing_nested_W07_origin.json。

候选尚需冻结配置后额外确认和全量合法重训，不能把折模型直接用于竞赛测试。没有新验证候选时保留96.513部署包，不伪造新提交件。

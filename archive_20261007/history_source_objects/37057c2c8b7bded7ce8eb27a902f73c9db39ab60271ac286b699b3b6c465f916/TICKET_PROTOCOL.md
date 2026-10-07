# 单张诊断票：E215_IndividualExpertSupervision

推荐人工提交已有 E215 包，不重新训练、不修改任何预测、不自动上传：

`D:\AI+钢铁2\research\20261002_until22\user_requested_more_candidates\packages\E215_IndividualExpertSupervision\求放过_bf_tap_predict_round2.zip`

ZIP SHA256：`bfb3c963b2db27db475abe023db40ebefed77485e403c067c906c95394661098`。内含唯一 result.csv，CSV SHA256：`c006fdaedbe9949173a2a18a00570b2a3102559944c40bcc1b272ce16aabc795`，322行。这不是当前最强包的替换建议，而是一张预先定义的诊断票。

**具体问题**：在固定 Iron 输出和相同官方样本版本下，历史局部验证中 E217 pooled recipe 高于 E215 individual-expert recipe 的排序，是否迁移到这两个实际 full-refit 部署包的官方 Time 指标？局部三折平均 score delta：E217 +0.001861554，E215 +0.000982568；E235 +0.002209223。这些是复用开发折的初始结果，不是新 holdout。已归档官方 E21796.5084、E23596.5136；E215 在该官方档案中明确标为未测试。

实际 ZIP 逐列核验：E215/E217/E235/旧已提交 parent 的322个ID顺序完全一致，Iron数值逐行精确相同，四个Time列互不相同。E215相对E235平均绝对预测差0.305664min。这些仅是输出差异，不是误差，也不揭示隐藏标签。共享 answer_sha 是评测答案/标签身份记录，不能当成预测一致证据。

该比较控制了输出分量及共享基线来源，但**不是单独改变 loss 的严格因果试验**：E215按原三折 inner epoch1/37/57中位数 refit37epoch，E217按1/0/3中位数 refit1epoch；E235另为SAM/11epoch。E215/E217使用同一历史 member_objective 源、同13个专家和同基础训练参数，目标分支不同，预算由各自原inner选择。新反馈测试的是这些已冻结部署配方的排序迁移，不能分离 loss、停止时钟、full-refit分布和训练随机性。若要求只改变loss的识别，需要另审同clock full-refit对照，现有包不满足，且本任务不授权新增训练。

**提交前**：root核对用户此前是否已提交这个精确CSV/ZIP；当前仅能说已有档案未记录，不能保证平台从未提交。若已有同内容回执，只读取该回执，不浪费第二次提交。也不要重传已知E235、E217或旧parent。parent已有01_T2W07b_TrainCal_Rebuilt官方记录及精确CSV，因此其零修正控制虽有科学用途，但不是新诊断票。

**人工单次提交后**：保存精确ZIP/CSV哈希、样本数、split、用户回执原文/截图来源、Iron WMAPE、Time WMAPE及score的实际显示精度。不可自动上传。Iron与已有相同列的0.035057报告值若不一致，或split/样本数改变，先标记比较不可解释，检查评测版本/包关联；不反推任何行标签。

**预先约定解释**：

- E215官方Time好于E217：这对固定部署包发生局部平均排序反转，支持“局部小增益排序不能稳定迁移”的诊断；不能推出 individual loss 因果更优。
- E215官方Time差于E217：该配对的局部排序得到同方向结果；不能证明所有local排序可靠，更不能解释为何E217的局部正增益在官方并未超越最强parent。
- 两者在显示精度下相同：本张票在该精度下不区分；不能说预测相同或真实效应为零，不通过反复小扰动寻求更细分辨率。
- E215好于/差于E235：仅给出固定Iron下本批次已冻结Time配方的排序。即便更好，也不是损失函数或训练机制的唯一原因证据。

一次 aggregate反馈不能识别子群、样本噪声、各行误差方向、full-refit失配或隐藏生成机制。只能用于归档和宏观研究方向判断，不能进入loss、epoch、权重、校准、梯度、RL奖励、逐行逆推或重复提交优化。若本次票据无信息，报告无信息，不追加变形票据。

# 10月2日冲第一研究：当前检查点

目标：按用户授权继续至北京时间2026年10月2日22:00验收，今日三次比赛提交由用户决定，不自动上传。只在D:/AI+钢铁，钢铁1/钢铁2和其他AI进程完全保护。

当前orthogonal_origin_v9已正常完成24个inner和20个唯一blind-refit，零失败；包含对照和refit，不能称44个独立新算法。source通过独立12项检查；原TT六个真实inner/outer控制的预测/ID/step/全部曲线逐位一致，历史森林与T2控制一致。完整独立saved-model/metric/curve复核仍由rfm_line进行中，以其FEEDBACK_REVIEW为准。

新正交TT direct相对原TT有改进，但各fold对更强实际本地祖先为-0.73396098、-0.77097631、-0.84051654分。两种残差结构全部选step0；阶段winner继承历史森林/回退T2，平均对匹配更强历史winner变化0。不能将继承收益、新head收益或弱TT进步冒称C063增益。

下一独立路线的OBLIQUE_ORIGIN_PROPOSAL已有原始来源和窄历史审查：已做B013固定PCA/SIR式投影后样条失败，所以新路线要求FIT驱动的方向与非线性函数交替更新以及全局corrective系数重解，同容量轴向/固定PCA控制。oblique_pursuit_v10源码仍由algorithm_scout准备；READY、必要独立测试、冻结和真实训练均为后续门槛，目前不能称训练中或已出分。

两份全量工程备选已真实训练2754条、推理322条，并经两独立进程复现。它们尚未证明超过C063，不计作新的官方成绩：

- full_export_v7/builds/magnitude_time4/submission/求放过_bf_tap_predict_round2.zip
- full_export_v7/builds/magnitude_dual12/submission/求放过_bf_tap_predict_round2.zip

C063完整源码、recipe与匹配本地控制缺口仍未解决；已核验的用户官方96.5134与领先96.53仅作记录，不进训练/选择/校准/reward，不和本地分相减。开发折已反复使用，原689未进探索reward。有限Bayesian模型确实吸收自己的inner反馈并选择有限分支，停止是语法耗尽；相关历史replay/noise-floor未校准，不宣称完整论文或任意源码自研究。

监督10-1-20服务器确认ACTIVE，每半小时短检查，不连续盯进程。20:30开始优先确认和完整导出，21:00不新开探索，22:00给真实完整候选和位置，随后仅暂停本条。实际新阶段以CURRENT_PHASE、SUPERVISOR及RESULT/FAILED为准，不重启正常结束driver。Git采用隔离index，main及他人脏修改不变，只发布源码与聚合证据，无行级数据/标签/模型/CSV/ZIP。

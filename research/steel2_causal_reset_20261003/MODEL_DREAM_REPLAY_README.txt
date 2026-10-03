模型 Dream 的可重放范围

model_dream/world.json 保存当时已记录的研究审查树，不包含训练数据、行级标签、预测、模型权重。policy_v0.py、policy_v1.py 是本轮独立模型实际写出的策略。replay.py 对策略只提供当前前缀反馈与 eligible 元数据；未知节点没有伪造成绩。

先在 model_dream 目录用 Python 执行 replay.py policy_v0.py baseline_static.py policy_v1.py，再执行 contracts.py，可重建被精简发布省略的完整轨迹并验证输入边界。不要使用 --construct 冒称原始 world 的再现：历史 ledger 后续发生了合法更新，旧输入文件的逐字节副本不完整，INPUT_BINDING_DRIFT_NOTE.json 明确披露了该限制。

这是相同历史池上的实际代码改写与回放，提案模型此前已见过历史汇总，不是盲测的 meta-OOD 评估。历史诊断效率变化不证明未来高炉分数提高。world 中当时未知的 P1 节点现已取得内部负反馈，只保留为历史回放；真实队列不能再把它当作未尝试的新配方。

dream_runtime/adapter.py 执行经过 root 审查的 model policy 对完整因果批次的选择；独立 runner 负责进程身份、源冻结、CPU/内存。策略停止时请求模型公开修订，不静默替换成静态调参菜单。新 D1 是否提高预测质量仍需实际实验。

发布内容仅源码和聚合证据。实际教师/数据/cache 仍有单独哈希绑定的本地绝对路径依赖，不是可直接移植的比赛模型包。

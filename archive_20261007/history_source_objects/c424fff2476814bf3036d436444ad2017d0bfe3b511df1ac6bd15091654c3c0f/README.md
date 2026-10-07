# 恢复线的外部选点桥接

本目录与运行中的 `representation_recovery_v1/snapshot` 分离。它不启动训练、不建立新的 outer 作业、不读取 outer 真值，也不修改原始 controller、worker 或状态。

`progress_review.py --forward` 只执行一次：读取已完成 RESULT 与独立 INNER_METRIC 的来源、完整事件/曲线前缀、实际 ID、保存模型和 checkpoint 哈希；以保存的 `best_source_result` 为选点。前向复核读取合法 FIT memory 和无标签 query features，不调用 optimizer。正在运行的阶段只能报告部分证据。

`provenance.py` 提供 `externally_selected(row, session)` 与 `recipe_from_selected_result(path)`。选中的文件必须是该训练段实际 latest 模型，RESULT、独立 metric 回执、原始 job、物理五字段盲数据和全部冻结源同时绑定。后续继续训练中的最新 checkpoint 不代表历史最佳，不能用其内部 `selected_state` 代替外部选点。新的导出预算必须来自实际已完成选点，观察窗至少8192；step0只继承父预测，不能作为新候选。

`full_export_recovery.py` 是旧完整导出源码的独立派生准备版。保留2754行官方全量 FIT、合法1836行规模 OOF 教师、2754行全量 query 教师、322行无标签推理、固定预算与两个 fresh process 复现流程。修改只涉及外部选点来源检查、模型入口 `recovery_model.py` 和新私有构建目录。原有三个基础模型源哈希逐位保留，新增恢复模型和完整 worker/source 绑定。

七项 `BRIDGE_PREFLIGHT_GATE.json` 已验证来源/选点不一致拒绝、step0拒绝、已有 outer 物理盲数据边界、正确模型入口及 synthetic fixed0 保存/加载。没有官方 FIT optimizer 更新，没有新的 outer refit，没有执行全量 train、导出或 fresh process 成品复现。因此不能把这份源码准备当成可提交 ZIP。

后续盲确认需独立新 wrapper：先从实际外部最佳记录冻结 config、seed、绝对训练预算和来源，再建立 fresh `parent_checkpoint=None` 的外层作业，绑定现有合法 outer 五字段胶囊。worker 仍只接受五字段盲数据并执行 `selection=None,fixed=True`。确认 gate 必须适配新的 `worker_query_truth_physically_absent` 字段和外部选点回执，不能直接调用旧 `verification.chosen_result` 或旧 `freeze`。只有所有盲产物/source/data/ID 与实际 T2、forest、C063 控制通过后，另一个 metric process 才能读取 outer 真值；结果不得回灌当前编排。

全量导出仅针对固定少量、有确认依据的实际非零新机制来源。参数、种子、lr、原风险不再另选；新的 full FIT 冷初始化，不能用研究折 checkpoint 冒全量模型。旧父教师是已审计历史父，本次 exporter 不重新训练它；OOF1836与query2754规模差、合法 FIT memory 的私有依赖、开发折复用必须在交付中明示。

root 审查源码及预检后再授权实际 candidate prepare/train/infer/verify。禁止拿尚未完整导出的折模型或 step0 继承补五个候选，工程复现也不等于官方分数改善。

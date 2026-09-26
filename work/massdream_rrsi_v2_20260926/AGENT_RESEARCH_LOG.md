# 模型参与研究程序生成的原始记录

## Round 00 — 2026-09-26T15:19:42.489356+00:00

**角色：** 当前 Codex LLM 子代理 `/root/history_audit_v2`，实际读取历史与 learner/engine 源码后提出 8 个可执行配方。没有调用外部付费 LLM API，没有 4096 次 LLM 调用。后续引擎的数千程序由有类型的组合/变异生成，需与本次 8 个模型提案分开计数。

完整机器记录：[agent_proposals/round_00.json](agent_proposals/round_00.json)。包含生成时间、输入摘要、实际阅读文件 SHA256、8 份完整 recipe、研究动机、限制和未实现操作。源码可能随后变动，输入 SHA 记录的是提案当时读取状态，不是冻结整个最终工程。

### 实际输入

- 当前冠军 96.4786；V20X 与 V20Y 同 Iron、不同 Time，表明目标级保留有效；Time 从 V16 起停滞。
- 非树三轮最佳冻结增益 +0.000499；纯非树和复杂门控未胜出，不能靠继续同一微调解释为全新路线。
- 53 条旧历史摘要缺少完整事件时序，因此不能对它们捏造因果 replay；新轮必须生成真实完整记录。
- 当前 learner 支持 resmlp、feature_attention、rff_ridge、local_ridge、spline_interactions、residual_mlp。可执行改变为目标坐标、表示、模型类、神经训练深度/宽度/轮数、有效正则参数及目标级部署。
- 当前 residual_mlp 的 teacher 是折内样条教师，**没有实现 V13/V16/V20Y 蒸馏**。因此此支线只能证明通用教师残差接口，而非历史模型辅助训练已经完成。

### 模型选择的八条起点

|提案|岛|实际结构改变|初始部署|
|---|---|---|---|
|iron_pressure_latent|exploitation|压力交互＋latent残差MLP，128宽、240轮|25% Iron方向|
|time_raw_pressure_reboot|time_reboot|直接原尺度＋压力MLP，128宽、240轮|完整替换Time|
|attention_raw_independent|fresh_origin|原字段token单层注意力，64宽、120轮|独立双目标|
|spectral_raw_basis|representation|sin/cos扩展＋随机傅里叶Ridge，原尺度|独立双目标|
|oof_spline_neural_residual|history_teacher|严格训练内OOF样条＋神经残差|独立双目标|
|raw_pressure_spline_revival|revival|压力扩展＋原尺度样条交互|50%双目标方向|
|rate_resmlp_independent|fresh_origin|速率—时长坐标的独立MLP|独立双目标|
|local_time_pressure_regime|time_reboot|压力空间查询局部加权Ridge|完整替换Time|

后两条是第二个 fresh-origin 和 Time 起点，不以只调整 mix 冒充不同研究方案。六岛首个提案应得到精确保留；未安排的提案只是待执行，不算已训练。attention 标准输入、64宽、depth0、120轮用于控制初始CPU测量成本，后续能否扩容根据真实耗时决定，不要求它先赢冠军才配继续训练。

### 执行接口与后续判断

`generate_population(..., proposals=envelope['proposals'])` 可消费这些提案。模型提出的“动作”是配方与动机记录，实际训练行为以最终 recipe 为准；不能仅因 operations 写了 REVIVE 就宣称检查点续训或自动代码修改。

已向引擎代理指出两项必须修复的问题：第一次导入后立即强制随机编辑会导致没有任何原始LLM方案被执行；有效指纹不得忽略 learner 真正使用的 ridge/depth/width，也不得把等价线性目标坐标当新方案。代理回复已修正，最终运行仍需以实际 selected_jobs/训练记录核对。

本批尚未看到任何新真实结果，不预测候选得分。下一轮由实际节点的目标级误差、训练耗时、参数规模、裁剪情况与父子关系驱动重新提案；记录是否真的保留原配方或进行了何种改变。失败的新结构有实质后代机会；无效参数和重复配方不再消耗拟合；两三次有效修改仍无信号时转向别的操作或新根。

### 冻结前修订：实际历史组件教师

上述初版保留为提案历史。实现代理随后加入 `teacher_kind='v16_components'`，我阅读了实际 `_teacher_v16` 后将教师提案更新为 `agent-r00-oof_v16_neural_residual`。原提案完整内容、修订时间、重读的 learner/engine/v16 源文件 SHA 全部保存于 JSON 的 `revisions`，不抹掉初版限制。

新教师在每个外层训练集内做 3 折 OOF，再拟合全外层训练集供评估使用。每次使用冻结代码里的 `IMQJointBasis` 与 `PSplineTime` 两个组件，Iron 由联合 log Iron/Time 与压力 log Time 按固定 0.35 系数重构，共 8 次组件拟合。这确实引入了历史代码结构，但**不是完整V16/V20Y模型蒸馏，也不加载在全训练数据拟合过的冠军预测充当OOF**。其收益仍然未知，必须在实际首批训练记录中确认 `teacher_kind` 和拟合计数。

## Round 01 — 2026-09-26T15:27:38.354285+00:00

实际读取 `runs/cpu_v2_01/round_00/RESULTS.json` 的六个真实节点、三折指标和学习器元数据，再生成 [agent_proposals/round_01.json](agent_proposals/round_01.json)。没有读取确认集结果或隐藏测试标签。源文件SHA和逐节点紧凑观察保存在JSON中。

|首轮路线|部署分差|独立专家分差|三折实际成本秒|
|---|---:|---:|---:|
|Iron pressure latent MLP|−0.068582|−2.209633|30.66|
|Time pressure raw MLP|−1.252820|−2.164218|29.62|
|字段注意力|−0.874503|−0.874503|74.29|
|Fourier RFF|−2.111362|−2.111362|0.35|
|历史V16组件教师残差|−1.819767|−1.819767|12.35|
|压力原尺度样条|−0.876841|−2.604133|0.30|

六条均三折全负，全部没有预测裁剪，不能把这些幅度解释为噪声级小退步。Iron部署“最接近零”来自25%混合和只替换Iron，不代表其独立学习最强。相反单层attention的独立结果相对最好，36,462参数、三折74秒，值得保护实质后代。教师支线没有teacher-only成绩，因此“神经纠偏过拟合”只是待测假设，不能判定历史教师无效。

第二批8案基于这些反馈：Iron移除压力扩展并用更小log网络；Time标准低频log RFF新根；attention转log并240轮；原尺度压力样条转标准字段log样条；历史组件教师改log残差并缩短纠偏；attention增加一层并240轮；局部log-Time新根；标准字段rate-MLP新根。没有只把mix缩小来制造进步，独立根均mix1，Iron保持原mix0.25。最后两条为备选而非已训练。

attention第二层240轮的三折预算估计接近300秒，来自首轮实测的粗倍率，并非实测新耗时。没有先要求胜出才准继续深入。JSON内 `desired_parent_id`、`based_on_node_ids` 和 `RATIONALE_EVIDENCE` 保存LLM实际参照节点；引擎可根据回放选择变异程序或不同执行父节点，最终以执行账本为准。所有训练仍从头拟合，**没有把配方继承称为检查点续训**。

这次是真实“首批实验反馈→模型重新提出配方”，但后续4096 typed变异依然不是4096次LLM调用；是否选到原案、修改了什么、是否真正完成训练必须继续对照selected_jobs和RESULTS。

## Round 02 — 2026-09-26T15:31:39.334036+00:00

第二轮实际出现了一个**搜索控制问题**：六个岛里五个执行 `local_ridge`，六个都不是精确的LLM原案。首次出现的家族新颖性优先级压过了已提出的attention深入方向。不是“模型想不到继续attention”，而是实际分配逻辑没有给这些已提出的方向执行预算。

第二轮实际三折：Iron local部署−0.067335（独立−2.596425）、Time local部署−0.616522（独立−2.926056）、fresh local −1.786815、representation local −2.467915、teacher −2.100395、revival local −2.879496。所有值都为开发比较，不是官方分数。local低成本约2.7–3.9秒/三折，不能据此给它五岛预算后称之为高效发现。

教师实际被改成 `log / 360 epochs / ridge=.1`，并没有执行模型建议的 `log / 120 / ridge=10`。因此“短残差已经尝试并失败”是错误结论。attention第二层与log延长、标准log样条、rate网络也没有实际执行。提案与执行必须逐条区别。

根代理已保存第一版不可变源码（版本标识 `a67280e30983c2a9`），并安排修复每家族最多2个任务、至少2个精确LLM提案、合法期望父节点以及超成本attention延后规则。这是由真实失败反馈触发的控制器修改，与模型精度进步分开记账。这里记录“修复请求及设计”，通过测试与下一轮实际生效需要后续执行记录证明；历史代码与负结果不能覆盖。

第三批 [agent_proposals/round_02.json](agent_proposals/round_02.json) 包含8案。六岛首发跨5个家族：log标准RFF Iron、两层raw attention Time、rate独立MLP、标准log样条、120轮强正则历史教师残差、240轮log单层attention复活。另有压力log RFF与小原尺度独立MLP备选。两个attention案都是唯一已观察attention根的不同后代，不捏造第二条已有attention谱系；实际 lineage 以调度器为准。

没有通过缩小mix制造新成绩，独立根继续完全替换；不读取确认集。每案实际节点引用、期望父节点、提案输入source SHA及R0/R1完整紧凑观察已保存。若引擎仍选择变异方案，应说明它从模型提案改了哪些有效计算字段，而不是统称“执行了模型方案”。

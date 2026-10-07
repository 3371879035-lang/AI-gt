# 云端研究根因与组合审查

本次完成只读有界审查。结论：云端已经有深训、训练修正和实际同折强父对照；失败主要表现为丢失强表示先验后泛化不足、部分过度拟合、支持集分布不匹配、同源误差相关和历史复用。没有证据证明父模型到达统计极限，也没有证据给出唯一“真正结构”。

## 当前亲核与证据边界

只读29份关键摘要/聚合指标/核心源文件，记录当前完整SHA256；独立从8条已存WMAPE复算得分，误差小于1e-10。没有重训、推理、读取逐行标签、加载模型、访问远程或运行档案脚本。此前档案的保存状态/轨迹审计均是其记录，不能冒充本次重新执行。

## 最重要事实

- **F1** 云端保存完整 W07/C063 新冷拟合源、同折结果和完整 V16 来源；它们不是只有测试CSV。精确历史数值复现仍有输入序列化/依赖差异限制。 证据：[chain_audit](C:/Users/huani/Desktop/AI+钢铁云/02_研究工程/cloud_steel_high_upside_20261001/c063_chain_audit/REPORT.md)，[cold_result](C:/Users/huani/Desktop/AI+钢铁云/02_研究工程/cloud_steel_high_upside_20261001/c063_cold_benchmark/COMPLETE_COLD_REFERENCE_RESULT.json)，[runtime](C:/Users/huani/Desktop/AI+钢铁云/02_研究工程/cloud_steel_high_upside_20261001/c063_source_inputs/extracted/c063_cold_source_20261002/src/parent_engine/canonical/canonical_source/runtime.py)，[c063_api](C:/Users/huani/Desktop/AI+钢铁云/02_研究工程/cloud_steel_high_upside_20261001/c063_source_inputs/extracted/c063_cold_source_20261002/c063_api.py)
- **F2** 主要预测强度来自平滑低阶几何及完整祖先链；同历史2065行的完整V16 96.3018009734接近冷C063 selected96.3025996998。C063只更改单成员0.0526785714权重，铁列保持父版本。 证据：[signal](C:/Users/huani/Desktop/AI+钢铁云/02_研究工程/cloud_steel_high_upside_20261001/baseline_signal_diagnostic/EVIDENCE_BRIEF_20261001.md)，[cold_result](C:/Users/huani/Desktop/AI+钢铁云/02_研究工程/cloud_steel_high_upside_20261001/c063_cold_benchmark/COMPLETE_COLD_REFERENCE_RESULT.json)
- **F3** 存在实际深训和有效改进，不能说云端完全没深入。RealMLP TD-S/TD/每epoch选择/固定4成员的repeat outer依次95.420536387、95.512776655、95.917489151、96.094517601，强父96.355826591仍领先。 证据：[realmlp_tds](C:/Users/huani/Desktop/AI+钢铁云/02_研究工程/cloud_steel_high_upside_20261001/realmlp_optimized_20261002/RESULT_BRIEF.md)，[realmlp_td](C:/Users/huani/Desktop/AI+钢铁云/02_研究工程/cloud_steel_high_upside_20261001/realmlp_regularized_20261002/RESULT_BRIEF.md)，[realmlp_select](C:/Users/huani/Desktop/AI+钢铁云/02_研究工程/cloud_steel_high_upside_20261001/realmlp_validation_selected_20261002/RESULT_BRIEF.md)，[realmlp_ensemble](C:/Users/huani/Desktop/AI+钢铁云/02_研究工程/cloud_steel_high_upside_20261001/realmlp_selected_ensemble_20261002/RESULT_BRIEF.md)，[realmlp_ensemble_metrics](C:/Users/huani/Desktop/AI+钢铁云/02_研究工程/cloud_steel_high_upside_20261001/realmlp_selected_ensemble_20261002/reports/RESULTS.json)
- **F4** TD-S完整24模型6144epoch/32256步几乎插值FIT；TD最终FIT WMAPE约0.055%-0.085%，repeat outer4.400%/4.575%。这项负结果不是短训或inactive。 证据：[realmlp_tds](C:/Users/huani/Desktop/AI+钢铁云/02_研究工程/cloud_steel_high_upside_20261001/realmlp_optimized_20261002/RESULT_BRIEF.md)，[realmlp_td](C:/Users/huani/Desktop/AI+钢铁云/02_研究工程/cloud_steel_high_upside_20261001/realmlp_regularized_20261002/RESULT_BRIEF.md)
- **F5** 表内episodic多列预训练在4k明显未充分优化，6k大幅恢复，8k变平且5/6内层下降。训练支持64/96/128直接改为全FIT1100-1836推理，24模型全部下降。 证据：[episode](C:/Users/huani/Desktop/AI+钢铁云/02_研究工程/cloud_steel_high_upside_20261001/table_episode_learner_20261002/sealed_readout_8000_20261002/RESULT_BRIEF.md)，[episode_6k](C:/Users/huani/Desktop/AI+钢铁云/02_研究工程/cloud_steel_high_upside_20261001/table_episode_learner_20261002/RESULTS_THROUGH_6000.md)，[context](C:/Users/huani/Desktop/AI+钢铁云/02_研究工程/cloud_steel_high_upside_20261001/support_context_full_20261002/REPORT.md)
- **F6** 误差协方差已被旧潜在坐标大量吸收。SUR c=.35后FIT-OOF相关仅.00908-.04223，offdiag对diag pooled-0.0007199202。不是遗漏一个通用多目标耦合就必然能突破。 证据：[sur](C:/Users/huani/Desktop/AI+钢铁云/02_研究工程/cloud_steel_high_upside_20261001/target_specific_sur/REPORT.md)
- **F7** 贝叶斯/平滑复杂化没有显示可观收益：平滑积分对MAP仅+0.00000295732，压力组层次对global repeat-0.00021529；soft tree采样未收敛应属未定，不能当模型负结果。 证据：[repeat](C:/Users/huani/Desktop/AI+钢铁云/02_研究工程/cloud_steel_high_upside_20261001/frozen_repeat_20261001/REPORT.md)，[pressure](C:/Users/huani/Desktop/AI+钢铁云/02_研究工程/cloud_steel_high_upside_20261001/pressure_group_hierarchy_20261002/REPORT.md)，[soft_tree](C:/Users/huani/Desktop/AI+钢铁云/02_研究工程/cloud_steel_high_upside_20261001/bounded_soft_tree_posterior/REPORT.md)
- **F8** 铁量误差在3条嵌套FIT大小路径的9次扩容中均下降；时长末段混合。零完全相同特征重复观测，无法拆分不可约噪声和遗漏信号，未证明父已极限。 证据：[signal](C:/Users/huani/Desktop/AI+钢铁云/02_研究工程/cloud_steel_high_upside_20261001/baseline_signal_diagnostic/EVIDENCE_BRIEF_20261001.md)
- **F9** 全部2754行历史已研究，历史/重复折不是独立确认；条件bootstrap不含重训和历史选择。官方96.5134是档案记载，当前审查没有重新绑定平台回执。 证据：[archive](C:/Users/huani/Desktop/AI+钢铁云/00_说明与校验/README_云端钢铁研究保存说明.txt)，[signal](C:/Users/huani/Desktop/AI+钢铁云/02_研究工程/cloud_steel_high_upside_20261001/baseline_signal_diagnostic/EVIDENCE_BRIEF_20261001.md)，[repeat](C:/Users/huani/Desktop/AI+钢铁云/02_研究工程/cloud_steel_high_upside_20261001/frozen_repeat_20261001/REPORT.md)
- **F10** GPU可缩短矩阵/网络训练，不会增加独立标签。许多CPU拟合只需分钟，而审查等待另计；对数百弱结构盲加算力不是已获证据的改进方向。 证据：[realmlp_tds](C:/Users/huani/Desktop/AI+钢铁云/02_研究工程/cloud_steel_high_upside_20261001/realmlp_optimized_20261002/RESULT_BRIEF.md)，[realmlp_select](C:/Users/huani/Desktop/AI+钢铁云/02_研究工程/cloud_steel_high_upside_20261001/realmlp_validation_selected_20261002/RESULT_BRIEF.md)，[episode](C:/Users/huani/Desktop/AI+钢铁云/02_研究工程/cloud_steel_high_upside_20261001/table_episode_learner_20261002/sealed_readout_8000_20261002/RESULT_BRIEF.md)

## 失败原因与可证伪对照

- **表示先验被丢弃或对弱父改进被误当接近强父**：high for listed recipes, not universal model-family theorem。必要对照：同FIT同预算对比raw输入、固定几何特征、几何可训练；完整V16/C063真实同折作为控制。
- **一部分端点训练过拟合，另一部分辅助任务训练还未充分；不能统一归为过拟合**：high for measured trajectories。必要对照：同时读FIT和选择曲线，真实optimizer/RNG续训；选择仅用自己的inner完成点，禁止outer回选。
- **同类专家误差高度相关且强模型头改动通路系数很小**：supported for existing chain only。必要对照：先算同FIT honest OOF残差互补和固定组件去除对照，不能从测试预测分歧推出质量。
- **训练/推理支持集规模变化带来明显分布失配**：all24 fixed intervention negative; cause decomposition not experimentally isolated。必要对照：在相同support-size训练/推理下单独对比池化/上下文长度，不能把全FIT推理当免费提升。
- **历史复用、多重比较、错误父身份容易夸大小正信号**：documented design limitation。必要对照：绑定源/orderedFIT/query/recipe/targets/official receipt；一次前瞻规则冻结，报告所有分支与选择成本。

## 可以组合的部分

|部分|可复用内容|边界|
|---|---|---|
|完整V16压力P-spline、核主效应和少量成对几何|把已验证数据高效结构作为输入表示/低阶解码约束；保留原始特征旁路|只截取338/1255列基础器而遗漏完整祖先链已低0.0578；不能宣称等同完整V16|
|RealMLP原生每epoch物理WMAPE选择+schedule-prefix refit|复用训练和选点协议，缩短从轨迹到可部署完整模型路径|它改善RealMLP但没有胜强父；不能从这些数字预报官方分|
|同FIT多成员平均|已有实际4-vs1改善的方差削减机制；仅固定成员/内层规则|历史stack/gating可能同构；更多同类专家不是更多独立信息，不建议种子/成员数扫参|
|FIT支持标签的情景网络|需要训练和推理支持集分布相容；若作为独立结构分支保留对照|whole-FIT推理24/24变差；多列重建/辅助监督不是TabPFN基础模型知识|
|嵌套OOF校准和跨目标latent重构|只在各自FIT内生成、拟合；复用完整父协议而非全量预测教师|既有.35转换已吸收大量共变，不宜再无证据叠加SUR|

## 优先结构建议（尚未训练）

**几何先验保持的冷启动双目标表示模型：先验证结构迁移，再决定组合**。现有原生训练/选点工程可改善神经估计，但raw表示统计效率仍弱；将被证实的低阶/压力几何显式嵌入表示，可能降低网络重复发现结构的样本代价。

FIT内标准化原始21numeric+nominal spout；并行FIT-only压力P-spline/少量已有合法成对基底与紧凑饱和形状。禁止用test或outer形成基底；supervised形状必须fold内重拟合。

目标特异低阶主通路和受限交互通路，双目标正值解码；可保留现有latent铁量/预测时长重构作为一个前瞻对照。不是仅在0.0527权重warm成员上增加小头，也不把完整V16数字冒作削减后的模型。

原生稳定优化与每完成段实际FIT/inner反馈；真实optimizer/RNG续训；自己的inner选择并冻结后冷refit外层。研究actor读取这些反馈决定继续/分支/停止，未知分支无虚构分数。

最低必要对照：
- 完整同FIT V16/C063/W07来源控制；E235若可完整重建则额外匹配，不能用其提交CSV代替
- 同初始化与更新预算的raw-only模型
- 固定几何表示模型
- 同几何表示可训练模型；只有这对差值才归因到可学习表示
- 任何固定组合必须在自己的inner OOF拟合，outer不得调权

现有compact saturation、CP、PPR、composed spline、上下文路由、LAD均已做；不能把上述名称拼接称新算法。必须由四项目合并同构检索确认具体表示和训练耦合尚未做；若已同构则不启动。

现有证据支持低阶平滑先验的重要性，不能识别唯一真结构或证明96.52/96.536可达。这个建议是有对照的结构迁移假说，不是分数承诺。

GPU用途：把同一结构的真实折内并行/可恢复长训练和匹配控制放上GPU，记录吞吐与有效训练步；GPU忙碌率不作为科学效果。CPU保持解析基底生成和小求解，不强迫搬迁所有旧模型。

## 如何缩短证据到候选的时间

- 使用云档案已有完整冷父API与source manifests建立同FIT基线，不再以提交CSV充当教师或长期声称缺整个祖先链。历史数值漂移仍需显式登记。
- 将标签隔离、有限性、保存模型推理和完整恢复作为早期硬检查；对清楚落后分支停止部署准备，不为它做反复全量终审。云RealMLP已使用essential exploratory closure，证明不必每个弱分支都做全量singleton/inventory才能做科学判断。
- 所有研究线用同一数据/折/完整父身份；候选导出提前准备独立队列，训练正信号确认后立即全量冷训和双进程复现；截止前不再依赖其他目录不可访问报告。
- 每个完整段反馈直接生成可执行的下一段决定；记录原因为优化不足、泛化变差、实现invalid或信息不足，不用论文名数量替代有效决策。

完整机器可读证据与当前文件SHA256见 REPORT.json。没有生成新ZIP，也没有对比赛成绩做预测。

## 精确的最小GPU诊断补充

另附 MINIMAL_GPU_PROPOSAL.json，选择一个已有精确own-inner折，只做普通风险P与概念局部线性一致性C各500真实更新。用FIT解析PSpline/IMQ的13+14块贡献作为27个冻结概念，两个头全幅生成logTime与latent logIron，采用原单位归一MAE；C增加Jg−theta约束。所有参数源/形状/配对/判读已列入JSON。该提案尚未实现、冻结或训练，未知增益为null。

此最小两臂先隔离“给定好几何后的可变系数泛化约束”，不能仅凭P/C推出几何优于raw。原始模型对照只有在数据、起点、配方与预算兼容时可比较。固定source几何是同FIT监督表示，不是row-excluded OOF，且只含两个源组件，不能冒称完整V16。

同构已核：云端dense field routing、CP高阶、PPR和pressure group hierarchy都做过；此建议的差别仅是“源拟合块概念+全输出可变系数+concept-Jacobian一致性”的具体组合，四项目全史是否重复仍待Root合并。

重要身份修正：Root转述钢铁2新查明E235作用于13个专家（总权重.4276785714）并有无.05输出上限的MLP coupling。本文.0526785714仅描述单C063成员，不得用于解释E235为什么提升小。云审查没有独立核验E235的这项源事实。

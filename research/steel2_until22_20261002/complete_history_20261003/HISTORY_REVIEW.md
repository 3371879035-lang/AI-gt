# 复赛已评分历史补全与预测范围审计

核对时间：2026-10-03T01:19:04.490287+08:00。此前 7 个只是后期有明确文件身份的子集，不能代表全部历史。

本次去重找回 **44 条复赛成绩记录**：43 条有直接/归档用户回执，另 1 条仅有二级历史报告。**41 条能绑定现存预测文件**；3 条保留歧义，不进入区间计算。不是平台账号完整提交导出，不保证已经找回所有上传。

核对 GitHub 的全部26个当前分支，读取474份相关回执/台账文档（按Git blob去重为35份），以及本地历史归档、用户粘贴的旧上下文、下载目录原 ZIP 与已交付文件。GitHub 多处重复记录只算同一版本一次。初赛335行文件、只生成未评分候选及本地研究round均不充当官方提交。

## 找回的成绩记录

| ID | 候选/版本 | 用户报告的官方分 | 预测文件可绑定 |
|---|---|---:|---|
| H001 | Historical_pre_DreamRSI_V2 | 96.2534 | 是 |
| H002 | V2 | 96.3589 | 是 |
| H003 | V3 | 96.3723 | 是 |
| H004 | V4 | 96.3619 | 是 |
| H005 | V5 | 96.3690 | 是 |
| H006 | V6 | 96.3848 | 是 |
| H007 | V7A | 96.3936 | 是 |
| H008 | V13 | 96.4345 | 是 |
| H009 | V14 | 96.4411 | 是 |
| H010 | V15 | 96.4431 | 是 |
| H011 | V16 | 96.4618 | 是 |
| H012 | V17 | 96.4662 | 是 |
| H013 | V18D | 96.4723 | 是 |
| H014 | V18E | 96.4745 | 是 |
| H015 | V19A | 96.4751 | 是 |
| H016 | V19A_Iron_V18E_Time | 96.4769 | 是 |
| H017 | V20X_Aggressive_Dual_2p5x | 96.4731 | 是 |
| H018 | V20Y_Iron2p5_V18E_Time | 96.4786 | 是 |
| H019 | LEAF_LATENT_IRON_10 | 96.4759 | 是 |
| H020 | V18A | 96.4599 | 未确定 |
| H021 | MDV2_TimeResidual_322 | 96.4825 | 是 |
| H022 | MDV2_Attention_Dual_1p5_322 | 94.0391 | 是 |
| H023 | ProductAugmented_322 | 96.5067 | 是 |
| H024 | AugmentedSparseJoint_322 | 96.5002 | 是 |
| H025 | Night_SparseAttention_Half_322 | 96.5011 | 是 |
| H026 | Night_SparseAttention_Calibrated5_322 | 96.4982 | 是 |
| H027 | T1_4seed_ProductTime | 96.5089 | 是 |
| H028 | T2_6seed_ProductTime | 96.5116 | 是 |
| H029 | R20_OOF5_Iron+ProductTime | 96.5038 | 未确定 |
| H030 | R25_RG12Ratio32 | 96.5052 | 是 |
| H031 | T5_union29 | 96.5090 | 是 |
| H032 | T5_union29med | 96.5077 | 是 |
| H033 | T5_A4_final | 96.5106 | 是 |
| H034 | unc_s125_k175 | 96.4922 | 是 |
| H035 | R20_OOF5_Iron_322 | 96.4753 | 是 |
| H036 | IronK3p5_x_W07bTrainCal | 96.5127 | 是 |
| H037 | T2W07b_TrainCal | 96.5130 | 是 |
| H038 | narrow_c41 | 96.5067 | 是 |
| H039 | IronK3p5_Parameter | 96.5114 | 是 |
| H040 | deep_c238 | 96.4990 | 是 |
| H041 | E235_WarmExpertSharpness | 96.5136 | 是 |
| H042 | E217_CorrectedPooledControl | 96.5084 | 是 |
| H043 | C063_Bilinear | 96.5076 | 是 |
| H044 | Unresolved_96.5134 | 96.5134 | 未确定 |

## 全历史与后期子集的差别

以下宽度为每一行各模型最大预测减最小预测，再在322行上汇总；单位为原CSV的铁量与时长单位。隐藏测试标签未读取，夹住真值的比例未知。

| 集合 | 可绑定记录数 | 不同铁列/时间列（8位小数） | 铁宽度均值 | 时间宽度均值 |
|---|---:|---:|---:|---:|
| 此前7个后期包 | 7 | 2 / 6 | 0.542046 | 1.089747 |
| 全部可绑定已评分历史 | 41 | 20 / 28 | 29.114909 | 7.688798 |
| 排除94.0391的Attention失败版 | 40 | 19 / 27 | 7.181854 | 3.026199 |
| MDV2之后的已评分历史 | 20 | 4 / 19 | 1.162839 | 1.630781 |
| 后期历史再排除unc贪心失败版 | 19 | 3 / 18 | 0.879637 | 1.563392 |

这次完整集合确实比7个包提供了更多预测分歧，旧的“只有两条铁列”结论只适用于原7包子集。分歧能用于研究哪些结构预测相同、哪些结构改动了样本形状；不能因历史预测落在最大/最小两端就认定真实答案在其中。预测既可能全偏高，也可能全偏低，总分无法判定每行的误差方向。

极差Attention版和unc版的敏感性统计单列，是为了区分范围变宽与预测变好。未根据官方回执拟合区间、选择每行答案或生成新候选。应在有标签的训练折上、同划分合法重建这些历史机制，检查分歧与真实误差以及组合收益，不能以全量部署预测替代折内验证。

## 仍然不确定的身份

- V18A＝96.4599：secondary_report_only_unbound。No direct official receipt, WMAPE pair, CSV/ZIP hash or exact artifact found in targeted early archive search.
- R20_OOF5_Iron+ProductTime＝96.5038：unresolved_receipt_to_exact_archive_mapping。Family-only receipt does not distinguish C1_R20IronOOF5_ProductTime and V22_R20Iron_ProductAugTime. They have different ZIP and CSV bytes. Do not choose either as official scored bytes without stronger upload evidence.
- Unresolved_96.5134＝96.5134：reported_score_only_file_identity_unresolved。Exact submitted ZIP/CSV identity missing; conflicting C063 attribution rejected.

两个R20分别记录：纯R20＝96.4753、R20加ProductTime＝96.5038。C063的直接用户回执是96.5076；排行榜96.5134没有可靠ZIP对应，不沿用后续错误归档。最新有明确文件身份的用户报告最佳仍为E235＝96.5136。

完整事件、来源文件与哈希、ZIP/CSV指纹及关联强度保存于 COMPLETE_SUBMITTED_HISTORY.json。只发布源码、成绩/哈希与聚合统计；不发布322行预测、标签、原始数据或模型。

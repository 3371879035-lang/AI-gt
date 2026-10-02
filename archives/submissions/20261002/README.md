# 高炉预测提交候选归档（2026-10-02）

本归档保存已生成的独立提交 ZIP 及其来源、哈希和用户提供的实测回执。当前最佳为 **Codex1 C063：96.5134**。仓库私有性和写入权限已核验；此归档位于独立分支，不改变 main。

## 已实测的四个候选

| 候选 | 用户提供的官方成绩 | Iron WMAPE | Time WMAPE |
|---|---:|---:|---:|
| [W07b/W07b_TrainCal_Rebuilt](candidates/W07b/W07b_TrainCal_Rebuilt/求放过_bf_tap_predict_round2.zip) | 96.5130（历史） | 未提供 | 未提供 |
| [DeepSeek/ld_combo6](candidates/DeepSeek/ld_combo6/求放过_ld_combo6_bf_tap_predict_round2.zip) | 96.5121 | 0.035057 | 0.034701 |
| [Codex1/C063_Bilinear](candidates/Codex1/C063_Bilinear/求放过_bf_tap_predict_round2.zip) | 96.5134 | 0.035057 | 0.034675 |
| [Codex2/01_PairedMean_Product_PC](candidates/Codex2/01_PairedMean_Product_PC/求放过_bf_tap_predict_round2.zip) | 96.5076 | 0.035057 | 0.034791 |

上述成绩由用户在当前对话提供，归档未调用比赛平台重新验证。W07b 96.5130 是历史回执，未补造未提供的 WMAPE 或提交时间。其余15个候选（12个本地、3个原云端）均标为**未实测**；本地开发分数、预期分及全量导出成功都不能代替官方成绩。

三次新回执中的平台 answer_sha256 均为 ef2a5fa946f504b39e952c0d27875e0fd563e0800fdeaa6b85ea1dc82bcc03d7。它保存在回执字段中，**不作为上传 CSV 哈希**；原 ZIP 与 result.csv 的独立 SHA256 见 INDEX.json。此前嵌套总包的提交失败属于格式问题，不能解释为模型得分0。

## 归档范围与文件

本次计划19份：W07b 1份、DeepSeek 5份、Codex1 5份、Codex2新全量5份、dot云端3份。现已归档全部19份（本地16份、原云端3份），按原 ZIP 字节 SHA256 去重，共19个原始 ZIP；逻辑候选映射完整保留。

dot原云端3份已补齐：Library 原文件 steel_cloud_candidates_20261001_2000.zip（libfile_430963283f388191aab3f39240d713f2）由电脑现成的 WSL Linux 环境按当前标准 Library 流程下载并保存、核验全部元数据。仅提取其中三份原始 submission ZIP，逐份核对原清单 ZIP/CSV 哈希；未安装工具、改 helper、调整安全权限或上传工程包。三份均未实测，此次不涉及后续研究的新候选。

| 来源 | 候选 | 官方实测 | ZIP SHA256前16位 |
|---|---|---|---|
| W07b | [W07b_TrainCal_Rebuilt](candidates/W07b/W07b_TrainCal_Rebuilt/求放过_bf_tap_predict_round2.zip) | 96.5130 | 7a73bdc3d2eac505 |
| DeepSeek | [ld_combo6](candidates/DeepSeek/ld_combo6/求放过_ld_combo6_bf_tap_predict_round2.zip) | 96.5121 | b50ff57dc9f13b19 |
| DeepSeek | [ld_w80a45k29](candidates/DeepSeek/ld_w80a45k29/求放过_ld_w80a45k29_bf_tap_predict_round2.zip) | 未实测 | 96bb1420078457a4 |
| DeepSeek | [ld_w78a45k29](candidates/DeepSeek/ld_w78a45k29/求放过_ld_w78a45k29_bf_tap_predict_round2.zip) | 未实测 | 53d30ba64a638156 |
| DeepSeek | [ld_w76a47k29](candidates/DeepSeek/ld_w76a47k29/求放过_ld_w76a47k29_bf_tap_predict_round2.zip) | 未实测 | f5f26dccb72413e3 |
| DeepSeek | [ld_w74a48k29](candidates/DeepSeek/ld_w74a48k29/求放过_ld_w74a48k29_bf_tap_predict_round2.zip) | 未实测 | a853997339a1a9cb |
| Codex1 | [C063_Bilinear](candidates/Codex1/C063_Bilinear/求放过_bf_tap_predict_round2.zip) | 96.5134 | 4b4f78520ff14619 |
| Codex1 | [C063xC064_EqualBlend](candidates/Codex1/C063xC064_EqualBlend/求放过_bf_tap_predict_round2.zip) | 未实测 | 9ec8504d06d0bb77 |
| Codex1 | [C062_Attention](candidates/Codex1/C062_Attention/求放过_bf_tap_predict_round2.zip) | 未实测 | 369378892a3338f2 |
| Codex1 | [C064_AttentionPC](candidates/Codex1/C064_AttentionPC/求放过_bf_tap_predict_round2.zip) | 未实测 | a5daa67cf2f9e96f |
| Codex1 | [C093_TargetScoreTangent](candidates/Codex1/C093_TargetScoreTangent/求放过_bf_tap_predict_round2.zip) | 未实测 | 0637d75c9a30df4b |
| Codex2 | [01_PairedMean_Product_PC](candidates/Codex2/01_PairedMean_Product_PC/求放过_bf_tap_predict_round2.zip) | 96.5076 | 05bcd3de44c20f2c |
| Codex2 | [02_V18_RowContext_Product](candidates/Codex2/02_V18_RowContext_Product/求放过_bf_tap_predict_round2.zip) | 未实测 | 88736ecffe99b336 |
| Codex2 | [03_V13_FeatureTask_Product](candidates/Codex2/03_V13_FeatureTask_Product/求放过_bf_tap_predict_round2.zip) | 未实测 | 4d2fb6ce69af4b00 |
| Codex2 | [04_V14_Jacobian_Product](candidates/Codex2/04_V14_Jacobian_Product/求放过_bf_tap_predict_round2.zip) | 未实测 | df6c22b25a0d2559 |
| Codex2 | [05_V12_LocalContext_Product](candidates/Codex2/05_V12_LocalContext_Product/求放过_bf_tap_predict_round2.zip) | 未实测 | 1c3de8295752e5af |

| dot_cloud | [candidate01_gp_primary](candidates/dot_cloud/candidate01_gp_primary/candidate01_gp_primary.zip) | 未实测 | ac934833f4153e8e |
| dot_cloud | [candidate02_gp_compact50](candidates/dot_cloud/candidate02_gp_compact50/candidate02_gp_compact50.zip) | 未实测 | 733063e7ec664914 |
| dot_cloud | [candidate03_guarded_compact](candidates/dot_cloud/candidate03_guarded_compact/candidate03_guarded_compact.zip) | 未实测 | 03374397ded9fea7 |

所有提交 ZIP 原样复制、未重压；每个仅含 result.csv，恰好322个官方 V2测试样本编号，顺序正确，列为 sample_id,pred_tap_iron,pred_tap_time_len，预测值有限且为正。每个目录内的 ZIP 可以作为独立比赛结果包使用。**不要将整个仓库、整个归档目录的压缩包或模型工程 ZIP 上传到比赛结果入口。**

归档未包含原始数据、标签、凭据或大型模型工程包；未训练、控制现有代理、自动提交比赛、合并分支或强推。

- [完整索引与回执](INDEX.json)
- [归档文件SHA256](SHA256SUMS.txt)

## Codex2全量包的范围

Codex2五包来自 research/full_export_top5_20261001/delivery/SUBMISSIONS。现成报告记载20个教师冷训、15个全量成员（12个有优化步数，3个冻结T2回退）；1号PairedMean无回退。冻结图结构、步数、mix及种子与此前OOF配方匹配，保存的独立进程复验CSV与提交CSV逐字节一致。本归档阶段只读核验现成输出，没有再次执行推断或训练。全量配方由三个历史折配方等权组合，不能把其成功导出当作新的独立留出验证。

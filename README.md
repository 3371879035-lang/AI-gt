# AI-gt — 当前接手入口

> **当前复赛已评分最佳：V19A Iron＋V18E Time＝96.4769**  
> Iron WMAPE `0.035092`；Time WMAPE `0.035371`；`synthetic_round2_v2`，322行。

官方分数来源是用户提供的评测回执，助手未在最新研究中独立查询排行榜。冠军唯一机器指针是 [CURRENT_BEST.json](CURRENT_BEST.json)，不得用本地CV成绩替换。

## 接手顺序

1. [CURRENT_BEST.json](CURRENT_BEST.json)
2. [COMPETITION_STATE.md](COMPETITION_STATE.md)
3. [当前冠军状态与指纹](work/v19a_iron_v18e_time_20260926/STATUS.json)
4. [当前冠军精确预测](work/v19a_iron_v18e_time_20260926/result.csv)
5. [SUBMISSION_LEDGER.csv](SUBMISSION_LEDGER.csv)
6. [最新CPU非树研究报告](work/non_tree_cpu_20260926/REPORT.md)与[状态](work/non_tree_cpu_20260926/STATUS.json)
7. [Dream-RSI历史索引](releases/DREAMRSI_INDEX.md)

## 冠军精确字节

- ZIP SHA-256：`15c8475b821cbcb88aba3e4921da59f5a49b0e64b5bc044acab18720ae46c145`
- result.csv SHA-256：`8ca161756182e59cafb505366025fbd1671ff24d7a8d3fe5d7bc374c01137282`
- answer SHA-256：`ef2a5fa946f504b39e952c0d27875e0fd563e0800fdeaa6b85ea1dc82bcc03d7`

配方为按sample_id对齐的V19A Iron原始列＋V18E Time原始列，不做额外跨目标传播。历史版本保留，不覆盖。

## 最近状态

- V19A原始组合：96.4751，已评分历史版本。
- V19B_time_alt_trajectory_probe：未评分保留候选，official_score仍为null。
- LEAF_LATENT_IRON_10：用户反馈96.4759，未晋级，见[研究状态](work/structural_depth_20260926/STATUS.json)。
- V18E：96.4745，历史冠军，见[原报告](work/v18e_direction_1p5x_20260925/REPORT.md)。
- V18F_direction_2p5x：withdrawn_unsubmitted，不是最新候选，也不是线上失败。

## 最新CPU非树研究

新树候选0、GPU0；360开发非树拟合＋280嵌套专家拟合、50元模型对象，八套冻结复核。最好的十折均值仅+.000499，一套划分负值，未通过事前每套+.02等大幅门槛。没有新提交包，没有新官方分数，冠军不变。

实际可核对的V2输入为四个样本/特征CSV，未提供时间戳或旧小时/事件表到当前sample_id的有效映射；不能用旧网页自动补造时间轴。原始数据版本、指标与隐藏测试标签边界以当轮DATA_AUDIT为准。

仓库存放研究摘要、状态、配方/附件指纹和已评分冠军CSV。完整本轮源码、模型、OOF证据及失败日志在会话附件 `AI_gt_NonTree_Research_20260926.zip`，不声称308MB研究包已全部上传。

更新：2026-09-26。只修正接手文档并归档研究，未修改CURRENT_BEST.json。

# 高炉多线结构研究收尾报告（2026-09-30）

## 结论

本次监督已在北京时间 2026-09-30 10:00 截止。冻结部署父版本 `T2_6seed_ProductTime` 未被替换；没有候选被批准为提交包，也没有上传官网。所有本轮新指标都是 `reconstructed_proxy_delta`，来自重建三折研究父代，不能当作历史 T2 exact、官方成绩或提交成绩。

暂停/收尾的原因是研究时限到达，并且最后完成批次没有形成可晋级候选。研究不是因为发现某个“高分”而暂停，也没有把训练分、代理分或官方分混在一起。

## 数据与父代门禁

原始历史开发目录只有 dev0/dev1/dev2 的 2065/2754 行，缺少完整的六成员 fold-local T2 OOF、Iron OOF 和精确 epoch provenance，因此原始父代不能被冒充为 exact OOF。随后建立了明确标注的 `READY_RECONSTRUCTED_3FOLD` 父代：

- 外层 `KFold(3, shuffle=True, random_state=903)`，每折 918 行；
- 每个外层训练集内再做 3 折 OOF；
- 6 个父 Time seed 加 anchor seed；
- 不读共享可变 `pool`，不读测试标签；
- 84 次父专家拟合，9 个单线程 worker 动态并行；
- 首次嵌套数组与独立重跑数组逐 key、逐位相等；比较证据保存在 `pc_next/snapshots/parent_oof_t2_20260930_2/nested_cold_replay_compare.json` 和 `pc_next/snapshots/research_parent_nested_20260930_1_cold_replay/`。

重建父代的全局 Time WMAPE 为约 `0.0366387`，它只用于本地结构诊断。Iron 外层数组是显式 NaN 占位，本轮所有新线只评 Time，未计算综合分。

## 完成的研究线

### T2 Time 深挖 / PC 状态线

`pc_next/t2_deep_time_proxy/run2/feedback.json`：

- 线性控制两 seed 的 pooled `reconstructed_proxy_delta` 为 `+0.00007857`、`+0.00008628`；第三折分别为约 `-0.000314`、`-0.000295`，折间不稳，不能晋级；
- `state_zero_update` 为约 `-0.00011712`、`-0.00006850`；
- `state_one_update` 为约 `-0.00007761`、`-0.00007034`；
- 状态更新线的训练 WMAPE 下降，但外层第三折恶化，说明训练曲线改善不等于泛化改善。

这条线按 RRSI 规则 pivot；没有提交包。

### 目标重参数化线

`pc_next/target_reparam_proxy_v2/feedback.json`：

- independent group log control：平均约 `-0.00009687`；
- shared zero-step：平均约 `-0.00016974`；
- shared one-step：平均约 `-0.00016315`；
- 曲线中内层训练下降但内层验证多处恶化，符合过拟合/失配诊断；
- `target_reparam_proxy_v2` 与 `_cold` 的六组预测文件哈希逐项相等。

没有候选晋级。

### Attention-PC 线

`pc_next/attention_pc_proxy_v2/run/attention_pc_proxy_v2_report.json`：4 个变体 × 3 外层折 × 2 seed，结果均低于重建父代：

| 变体 | 平均外层 Time WMAPE | 相对重建父代增益 |
|---|---:|---:|
| linear | 0.0367401121 | -0.0001028431 |
| Attention PC0 | 0.0375290749 | -0.0008918059 |
| Attention PC1 | 0.0381644627 | -0.0015271936 |
| Attention PC3 | 0.0379424615 | -0.0013051924 |

这条线的哈希在同一进程重初始化重复中一致，但不能写成独立进程双冷跑。现有实现是启发式状态修正 `z=tanh(z+0.1*(ctx-Wz))`，没有完整层级能量、输入重建和逐步能量记录；PC0/1/3 也不是同一训练权重下的零步/多步消融。因此它是可靠的负向诊断，不是对完整 Attention-PC 理论的否定。

### PC2、事件状态空间线

- `pc_next/pc2_no_attention/` 仍为 `blocked_before_training` / `not_run`，没有假造分数；
- `event_mapping_audit.json` 显示当前 `synthetic_round2_v2` 样本不能合法连接旧 `tap_history_train.csv` / `operation_hourly.csv`，因此状态空间线按数据边界审计阻塞；
- 没有使用匿名 ID、行号或未来信息伪造事件顺序。

## 研究完整性

没有使用 RL、收费 API、云 GPU或外部测试标签；没有自动上传。没有产生 322 行比赛提交 ZIP。旧官方最佳和冻结部署父代保持不变。本轮只保留源代码、快照、manifest、曲线、预测哈希和失败诊断，未把任一代理结果包装成官方成绩。

关键证据目录：

- `D:/AI+钢铁/research/overnight_20260929/pc_next/snapshots/research_parent_nested_20260930_1/`
- `D:/AI+钢铁/research/overnight_20260929/pc_next/snapshots/research_parent_nested_20260930_1_cold_replay/`
- `D:/AI+钢铁/research/overnight_20260929/pc_next/t2_deep_time_proxy/run2/`
- `D:/AI+钢铁/research/overnight_20260929/pc_next/target_reparam_proxy_v2/`
- `D:/AI+钢铁/research/overnight_20260929/pc_next/attention_pc_proxy_v2/run/`

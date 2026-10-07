# synthetic_round2_v2 事件映射审计

审计日期：2026-09-29（Asia/Shanghai）
审计范围：`D:\AI+钢铁\复赛_train`、`D:\AI+钢铁\复赛_test`，以及初赛公开表 `初赛数据集/train|test`。本审计只做结构/标识检查，不训练、不读取复赛测试标签。

## 结论

**复赛 synthetic_round2_v2 不能合法、可靠地把 `tap_history_train.csv`、`operation_hourly.csv` 或初赛样本接回去。**复赛说明明确要求不要继续接入初赛时间表；复赛样本是新的 `R2S_*` 合成编号，已给出样本级特征快照。当前建模应只用：

- `复赛_train/train_samples.csv` + `复赛_train/train_features.csv`；
- `复赛_test/test_samples.csv` + `复赛_test/test_features.csv`；
- 连接键为各自文件中的 `sample_id`。

若为构造新的低容量 state-space / predictive-coding 线，只能从这 21 个复赛特征、`spout_no` 和训练标签构造训练期状态；测试时只能使用 `test_features`/`test_samples` 可见字段。不能以 `spout_no`、行号、数值最近邻或外部初赛时间记录伪造事件顺序。

## 结构结果

| 检查 | 结果 |
|---|---:|
| 复赛训练行数 | 2754 |
| 复赛测试行数 | 322 |
| 复赛训练 `sample_id` 唯一 | 是，2754/2754 |
| 复赛测试 `sample_id` 唯一 | 是，322/322 |
| 训练样本与训练特征按 `sample_id` 一对一且顺序一致 | 是 |
| 测试样本与测试特征按 `sample_id` 一对一且顺序一致 | 是 |
| 复赛训练/测试 ID 交集 | 0 |
| 复赛训练 ID 与初赛训练 ID 交集 | 0 |
| 复赛测试 ID 与初赛 `test_a_samples` ID 交集 | 0 |
| 复赛训练/测试 ID 与初赛 `tap_history_train` 交集 | 0/0 |
| 复赛是否含 `reference_time` | 否 |
| 复赛是否含 `tap_no` | 否 |
| 复赛是否含 `clock` | 否 |

复赛训练编号形如 `R2S2_TRAIN_<12位十六进制>`，测试编号形如 `R2S_TEST_<12位十六进制>`；初赛编号形如 `BF4_<6位编号>`。没有可用的官方映射键。两个数据集的 `spout_no` 取值都为 1/2，但这是类别值，不是事件 ID 或时间键。

## 字段与数据源

复赛特征表包含 21 列：`air_volume`、`cold_air_press`、`hot_air_press`、`oxygen`、`hot_air_temp`、`coal_rate`、`humidity`、`gas_rate`、`furnace_top_press`、`upper_press_diff`、`lower_press_diff`、`total_press_diff`、`air_press_ratio`、`furnace_top_temp_avg`、`air_speed`、`furnace_throat_temp`、`pig`、`all_quality`、`consumption`、`fuel_rate`、`coke_rate`。

初赛历史表另外依赖 `tap_no`、`reference_time`、`tap_end_time`、`slag_time_len`、`break_slag_time_len`、`ladle_count`；初赛小时表依赖 `clock`。这些字段在复赛不存在，无法按官方口径进行 cutoff 或历史标签冻结。

在数值层面，复赛训练特征的 16 个同名炉况字段与初赛训练 `operation_hourly` 的 9360 行没有六位小数级完全匹配（交集 0）；复赛标签分布也不是初赛训练标签的逐值拷贝。这进一步排除了“按数值最近邻把复赛样本找回初赛事件”的做法。

## 合法建模边界

1. 复赛训练：`sample_id` 合并标签与快照，训练目标为 `tap_iron`、`tap_time_len`。
2. 复赛测试：只加载 322 行测试快照，不能访问真实目标；结果必须按 `test_samples.csv` 中的 `sample_id` 顺序输出。
3. 预测编码/state-space 可使用样本内可见炉况特征、`spout_no`、训练期目标派生的参数，但不能依赖测试样本之间人为排序，也不能把初赛时间表注入复赛。
4. 如果想利用“事件顺序”，只能寻找复赛包中实际存在的合法序列字段；本审计未发现此类字段。因此推荐的 fallback 是**无序样本级低容量 latent state / heteroscedastic residual**，而不是 tap-history 事件编码。

## 证据文件

完整机器可读结果：[`event_mapping_audit.json`](event_mapping_audit.json)。其中记录了各文件行数、列名、SHA-256、唯一性、连接键交集和字段边界。复赛官方说明原文：[`复赛_test/readme.txt`](../../复赛_test/readme.txt)。

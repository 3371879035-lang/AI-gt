# E235 暖专家：从零重训（自包含、离线、CPU）

本目录可在**全新环境中从官方数据从零重训** E235 暖专家，并复现与随包冻结件**逐字节一致**的预测列。

## 一键重训

```bash
cd AIC-2026-53177580-算法代码/e235_warm_expert_train/research
python -X utf8 -B export_requested_e235.py train --data-dir <官方数据目录>
```

- 官方数据目录需含 `train_samples.csv`、`train_features.csv`、`test_samples.csv`、`test_features.csv`（组委会提供，本材料不附带）
- 实测：**约 3 分钟**（CPU，11 个固定 epoch）
- 产出：`research/user_requested_E235/MODEL_REPRODUCTION/`（含新训练的 `e235_model.joblib`）
- 该目录已存在时会拒绝覆盖（安全设计），重跑请先改名或删除旧目录

## 训练后验证（应与随包冻结列逐字节一致）

```bash
cd research/user_requested_E235/MODEL_REPRODUCTION
python -X utf8 -B run_requested_e235.py --kit . --data <官方数据目录> --out ../../验证输出
# 期望：result.csv sha256 = 0208ac203b37fc23c09905620287097567e9c78e555d4c6b0eb13d61c8c4c52c
```

实测（两次独立重训）：

| 项目 | 实测值 |
|---|---|
| 训练耗时 | 约 3 分钟 |
| 训练后 `e235_model.joblib` 哈希 | `55B84C4C…`、`D73DA5A5…`（不同机器/进程会不同，属正常） |
| **预测列（result.csv）** | **逐字节一致：`0208AC20…`**，时间列 max abs diff = 0 |
| 是否使用测试标签 | 否（`test_labels_used=false`） |
| 是否联网 | 否（脚本内禁用 socket） |

## 与当年研究脚本的唯一差异（两处，均已标注）

1. `BASE` 路径改为本包内的 `baseline_96p513/`（原为研究机的同级目录）；
2. 官方四表改为通过 `--data-dir` 读取（原为读取 `复赛_train.zip`/`复赛_test.zip`），**算法、种子、epoch、样本范围完全不变**。

## 目录说明

| 路径 | 内容 |
|---|---|
| `research/export_requested_e235.py` | 训练入口（上述两处路径改写） |
| `research/data/` | 训练前置：`dataset.npz`、`parents_w07/`（三折行外教师）、`warm_experts/`（暖启动权重与清单） |
| `research/jobs/`、`research/results/` | 当年选定的训练配置与结果记录（固定 epoch=11 的来源） |
| `baseline_96p513/MODEL_REPRODUCTION/` | 基座模型包（无训练后的 `e235_model.joblib`） |
| `20261001_until20/cache/canonical_data/canonical_fits/` | dev0 规范拟合（教师推理所需） |
## 自包含性（已隔离验证）

- 原始源码快照随包：`snapshots/19c608ff0c59b37bfb9b/`（`warm_sharpness.py`/`sharpness.py`/`experiment_worker.py`，哈希与作业记录一致）
- 暖启动权重清单（`data/warm_experts/dev*/manifest.json`）内的路径已改为包内相对路径（`weights/<id>/weights.pt`、`source/distribution.py`），训练脚本内置解析器，兼容旧绝对路径
- 规范拟合（`20261001_until20/.../canonical_fits/<id>/`）随包
- 隔离验证：把旧研究目录整体改名后，本训练入口仍能跑完（独立重训），推理结果与冻结列逐字节一致（0208AC20...）

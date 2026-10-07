# E235 暖专家：固定 11 轮暖启动重训（自包含、离线、CPU）

本目录可在**全新环境中，从随包本队自训练初始化参数出发，在官方训练数据上执行固定 11 轮暖启动 refit**，并复现与随包冻结件**逐字节一致**的预测列。它不是把全部祖先模型重新随机初始化训练；最终已训练参数和本训练脚本同时交付，参数与训练前置分类见作品根 README 第七节。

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
# 接续上一命令块，当前位于 e235_warm_expert_train/research：
cd user_requested_E235/MODEL_REPRODUCTION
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

## 研究脚本的交付路径适配

1. 精简包不再重复保存 `baseline_96p513/MODEL_REPRODUCTION/`。训练入口保留兼容定位，并在该目录不存在时自动使用同一算法目录下的 `e235_warm_expert/`：复制推理包、自训练初始化与父模型参数，排除最终 `e235_model.joblib` 后实际重新训练；
2. 官方四表改为通过 `--data-dir` 读取（原为读取 `复赛_train.zip`/`复赛_test.zip`），**算法、种子、epoch、样本范围完全不变**。

## 目录说明

| 路径 | 内容 |
|---|---|
| `research/export_requested_e235.py` | 固定 11 轮暖启动训练入口，官方数据由 `--data-dir` 指定 |
| `research/data/` | 训练前置：`dataset.npz`、`parents_w07/`（三折行外教师）、`warm_experts/`（行排除教师专家权重与清单） |
| `research/jobs/`、`research/results/` | 当年选定的训练配置与结果记录（固定 epoch=11 的来源） |
| `../e235_warm_expert/` | 随包基座推理包；`models/` 中 13 个本队自训参数是最终全量 refit 的直接初始化。复制时不沿用最终 `e235_model.joblib`。 |
| `20261001_until20/cache/canonical_data/canonical_fits/` | dev0 规范拟合（教师推理所需） |
## 自包含性（已隔离验证）

- 原始源码快照随包：`snapshots/19c608ff0c59b37bfb9b/`（`warm_sharpness.py`/`sharpness.py`/`experiment_worker.py`，哈希与作业记录一致）
- 暖启动权重清单（`data/warm_experts/dev*/manifest.json`）内的路径已改为包内相对路径（`weights/<id>/weights.pt`、`source/distribution.py`），训练脚本内置解析器，兼容旧绝对路径
- 规范拟合（`20261001_until20/.../canonical_fits/<id>/`）随包
- 隔离验证：把旧研究目录整体改名后，本训练入口仍能跑完（独立重训），推理结果与冻结列逐字节一致（0208AC20...）

# Round17：高炉铁次预测半决赛续接包

本包对应 `synthetic_semifinal_v2`：2,754 条训练数据、548 条半决赛测试数据。

**原约定三折、三种子均分为 96.4500472787，相对 Round16 的 96.4364882332 提高 0.0135590455。目标 96.48 尚未达到。**

用户回传的最佳官方成绩 96.5499 属于 Round16。本包没有新的官方成绩记录；新文件须实际提交后才能得到官方分数。

交付期间另发现同源对话新增了 `round17_grouped_lattice_curvature_cubic` 路线，其报告三折均分为 96.4505364944。本包是**强参数共享时间路线**，两份同名 Round17 不能混用。另一条路线的源码和完整 OOF 当时尚不可获取，本轮未进行未经验证的融合。它的预测 CSV SHA256 以 `20538b13` 开头，本包以 `7efb6d8b` 开头；参考说明见 `concurrent_round17_reference.json`。

## 提交结果

`round17_outputs/round17_bf_tap_predict_semifinal.zip` 是提交压缩包，根目录只有 `result.csv`。预测包含全部 548 个测试编号以及 `pred_tap_iron`、`pred_tap_time_len` 两列。

CSV SHA256：

```text
7efb6d8bdfe295cbf90ff5207344628ffd1890034d2bb63bb2a2f1f114b55433
```

## 验证结果

每个种子先拼接完整 2,754 行 OOF，再计算官方 WMAPE 综合分；最后对三个分数等权平均。

| 三折种子 | Round16 | Round17 | 提升 |
|---:|---:|---:|---:|
| 20261031 | 96.4393845580 | 96.4528385092 | 0.0134539512 |
| 42 | 96.4375554477 | 96.4570058559 | 0.0194504083 |
| 20261101 | 96.4325246940 | 96.4402974711 | 0.0077727770 |
| 三种子均值 | 96.4364882332 | 96.4500472787 | 0.0135590455 |

配置冻结后的新三折种子 `110217`：Round16 为 96.4253379401，Round17 为 96.4390486333，提高 0.0137106932。该划分未用于本轮配置选择，但仍使用同一批训练标签，不能等同于新的独立测试数据。

主验收保持原种子和原评分口径，未使用“先平均跨种子预测、再评分”的其他指标代替。

## 环境与命令

本轮实测环境：Python 3.12.14，CPU；准确依赖版本见 `requirements.txt` 和 `round17_environment.json`。不需要 GPU、外部预训练权重或在线推理服务。

在解压后的本目录执行：

```bash
python -m pip install -r requirements.txt

# 从已保存模型推理并与已交付 CSV 逐字节核对
python run_round17.py predict

# 从头重训内部三折、Round16 基础流水线和 Round17 新模块
python run_round17.py train

# 汇总包中已保存的九个开发折结果，不重新训练
python run_round17.py validate --seeds 20261031 42 20261101 --folds 3

# 从头重建约定三折、三个种子的完整验证
python run_round17.py validate --rebuild --seeds 20261031 42 20261101 --folds 3 --jobs 2

# 从头重建冻结后的确认划分
python run_round17.py validate --rebuild --seeds 110217 --folds 3 --jobs 2
```

`train` 会更新 `round17_outputs` 中的模型、CSV 和提交 ZIP。`predict` 写入 `reload.csv` 并检查与交付结果一致。`validate` 若某个保存折不存在，会训练该折；加 `--rebuild` 则全部重新训练。`--jobs 1` 可降低并行内存使用。

独立目录已实际从头训练，并逐字节得到相同 CSV。它与只重载已有模型是两项不同验证，证据见 `round17_reproduction_manifest.json`。

## 新模型的作用

`model17_shared.py::Shared17Regressor` 以正确分支的 Round16 为基础，对时间主响应的幅度加入强共享约束。候选幅度比为 `[1.75, 1.8, 1.875, 1.9, 2.0]`，每个训练折只按自身训练目标函数选取；九个开发折中八折选择 1.875，一折选择 1.9。

约束以有限惩罚实现，因此应称为强参数共享，不能声称已精确恢复生成公式或严格消去了全部相关参数。新时间函数相对 `0.75 × 原时间函数 + 0.25 × 原共享函数` 形成修正，同时保留内部折外校准差、既有时间分支的小修正，以及一个小步长原尺度平滑 MAE 校正。

设 `d = 2 × time_main + time_calibration`、`l = log(r3_time / r2_time)`，最终组合为：

```text
iron = iron16 * exp(0.38*d) + 0.25*raw_iron_delta
time = time16 * exp(d + 0.5*l) + 0.25*raw_time_delta
```

原尺度校正拟合 R16 的训练残差，最后相加。各个监督模块只接收当前外层训练行的标签。`CTX` 沿用原方案的公开无标签输入上下文，包括公开训练和测试特征；ID 仅用于关联和输出。

## 文件导航与续接

- `round17_validation_metrics.json`：本轮主指标、确认划分与目标差距。
- `ROUND17_REPORT.txt`：研究结论、有效结构、失败实验和下一步边界。
- `round17_outputs/`：模型、结果、提交 ZIP、全量训练记录。
- `round17_validation/`：九个开发折和三个确认折的逐样本结果、索引及来源。
- `round17_results/`：完整 OOF 汇总数组。
- `frozen17_shared.json`、`round17_freeze_manifest.json`：冻结配置和源码哈希。
- `analysis_shared/`：幅度共享、训练内比例选择和组合研究。
- `analysis_sign/`：原尺度残差、层间消融、内部 OOF/PRESS 诊断和独立审阅。
- `analysis_distribution/`、`analysis_projection/`、`analysis_iron/`：分布、正交压缩、铁量结构研究与否决结果。
- `analysis_integrated/`：将新结构插入早期主模型后完整重训的失败实验。
- `analysis_curvature/`：依据另一份报告的方法描述独立实现的铁量曲率试验，未达到预定推广门槛。
- `previous/`：继承的源代码、官方数据及必要历史依赖，保留其相对路径。
- `outputs/result.csv`：正确 Round16 的历史预测，仅作全量重训一致性对照。

未打包可重新构建的逐折大模型缓存；相应缓存生成脚本和逐样本实验结果仍保留。旧依赖中的历史报告和分数属于原来的版本，当前结论以本 README 和 `round17_validation_metrics.json` 为准。

普通复现请使用 `run_round17.py`。`analysis_shared/verify_frozen.py` 是原始冻结记录的生成脚本，会改写冻结时间戳，不应作为冻结后的日常复核入口。修改模型源码后请重新冻结并使用 `--rebuild`。

## 官方依据

赛题与评分规范：https://www.aicomp.cn/tracks/tracks-6/4177.html

半决赛最新赛程：https://www.aicomp.cn/notice/notice-4/5540.html

当前 V2 数据协议以官方包内 `SEMIFINAL_GUIDE.txt` 为依据：编号和行顺序不表示生产时间；不得用它们构造前后铁次关系。

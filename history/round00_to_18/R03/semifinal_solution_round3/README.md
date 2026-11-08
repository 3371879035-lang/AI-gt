# 高炉铁次预测半决赛 V2：第三轮方案

模型版本：`round3_20261031`。

本版沿用官方基线的 `train_test_split(test_size=0.2, random_state=42)`，2203 条训练、551 条验证，得分 **96.5058076811**。三种固定种子各做五折交叉验证，均分 **96.3992815225**。平台隐藏测试尚未计分。

## 本地验证结果

| 验证口径 | 第二轮模型 | 第三轮交付模型 |
|---|---:|---:|
| 官方固定 80/20，seed 42 | 96.4376554041 | **96.5058076811** |
| 五折，seed 20261031 | 96.3850161111 | **96.4024092648** |
| 五折，seed 42 | 96.3756551386 | **96.3946820004** |
| 五折，seed 20261101 | 96.3850435945 | **96.4007533024** |
| 三次五折平均 | 96.3819049481 | **96.3992815225** |

同一固定 80/20 划分上，官方 HGB 基线为 95.5275409932，第一轮模型为 96.4303591968。第三轮相较第二轮，固定验证提高 0.0681522769 分，重复五折平均提高 0.0173765744 分。

固定 551 条验证的 WMAPE：出铁量 0.034756936907535，出铁时长 0.03512690947055446；对应 MAE 为 18.6962296953 吨、4.5016965860 分钟。

所有划分都已用于开发和模型选择。每次拟合只使用当前训练折，验证标签仅用于算分；这些结果是开发验证成绩，不是新的独立测试成绩。重复验证先对每行跨重复的绝对误差取平均，再按官方公式聚合，未将不同重复的预测先平均以抬高分数。

## 最终模型

预测为 70% 新结构模型与 30% 第二轮模型的加权平均。配置全部固定在 `config.json` 和 `round2_config.json`。

新结构模型在 log 空间拟合少量明确的主效应：时长使用 erf、tanh、softplus、atan，另有煤率与质量指标的 tanh 乘积交互；铁量比例项使用四个 tanh 和一个正弦函数。比例目标为 `iron / time**0.38`，推理时使用模型预测的时长。各曲线中心向当前训练折的特征中位数收缩，时间、铁量两端的中心正则均为 3。

铁量另加稀疏残差修正。13 个特征经标准化、三次多项式展开和再次标准化后，Lasso 以 `alpha=0.0015` 拟合训练行上的 log 残差。全量模型从 559 个候选项保留 17 个非零系数。时长不使用此残差修正。这个步骤是训练内残差拟合，完整流程在外层验证折重新训练；它不是内层 OOF 堆叠。

`sample_id` 只用于一对一合并和输出。模型输入固定为 21 个数值特征与 `spout_no`，代码在 fit、predict 时显式筛除 ID 和标签。未使用外部训练数据、预训练权重或在线推理服务。

## 环境

Python 3.11 或更高版本；本次实际运行 Python 3.12.14。依赖版本固定在 `requirements.txt`。普通 CPU 即可；本环境全量训练约 0.395 秒，548 条推理约 0.020 秒，时间随机器而变。

## 复现

在解压后的本项目目录执行：

```bash
python -m pip install -r requirements.txt
python prepare_data.py "半决赛V2(1).zip" --output data
python run.py validate --data-dir data --output-dir outputs
python run.py train --data-dir data --output-dir outputs
```

`prepare_data.py` 也支持按其 `--help` 所示方式传入官方内层训练、测试 ZIP。数据包有重复的 `(1)` 副本时会使用一份规范数据，并核验官方 manifest。

验证输出包括固定 80/20、三组五折、每折指标及对应预测数组。训练命令使用全部 2754 条标签生成新模型与 548 条半决赛预测。

重载已训练模型推理：

```bash
python run.py predict --data-dir data --model outputs/model.joblib --output-dir replay
```

本次在独立进程重载模型后，`replay/result.csv` 与交付 CSV 逐字节一致。SHA-256：

```text
ed58825d47e7b95ca3cdada7052f3ca96081c10f7002b8dd2ee2e0bcce4b786b
```

## 提交文件

上传 `outputs/teamname_bf_tap_predict_semifinal.zip`。ZIP 根目录只有 `result.csv`，包含全部 548 个 `SFV2_TEST_*` 编号，每个出现一次，列顺序为：

```text
sample_id,pred_tap_iron,pred_tap_time_len
```

所有预测均为非负有限数值。工程源码包用于复现和作品材料，平台计分使用上述结果 ZIP。

## 文件索引

- `model.py`、`config.json`：最终模型拼装及固定参数。
- `pure_model.py`、`median_model.py`：低参数函数与中位数中心先验。
- `sparse_model.py`：铁量稀疏残差修正。
- `previous_model.py`、`baseline_model.py`、`adaptive_gam.py`、`interaction_model.py`、`round2_config.json`：冻结的第二轮组成模型。
- `run.py`、`prepare_data.py`、`requirements.txt`：数据准备、验证、训练与推理。
- `outputs/model.joblib`：全量训练模型，340680 字节。
- `outputs/validation_metrics.json`：全部正式验证指标。
- `outputs/fixed_holdout.npz`、`outputs/repeat_oof.npz`：逐样本验证证据。
- `outputs/submission_check.json`、`outputs/reproducibility_check.json`：提交格式和重载复现记录。
- `outputs/sparse_terms.json`：全量模型保留的稀疏项。
- `selection_record.json`：选型口径与源码哈希。
- `research/`：本轮搜索、比较和审查结论。
- `docs/technical_report.pdf`：第三轮完整技术报告。

资料来源：官方数据包 `SEMIFINAL_GUIDE.txt`、`data_dictionary.csv`、`baseline.py`；赛题页 https://www.aicomp.cn/tracks/tracks-6/4177.html ，半决赛通知 https://www.aicomp.cn/notice/notice-4/5540.html 。

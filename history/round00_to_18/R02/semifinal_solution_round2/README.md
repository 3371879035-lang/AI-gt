# 半决赛 V2：第二轮优化方案

模型版本：`round2_20261031`。

**本轮仍未验证达到 96.6。** 三组预先固定随机种子的五折交叉验证中，上一版平均为 **96.367465**，本版平均为 **96.381905**，提高 **0.014440**。隐藏半决赛测试分数尚未知，程序已经为本次 548 个测试样本生成新预测。

## 一、验证口径

第一轮的 96.430359 是当时预先保留的 551 条样本上的独立结果。该批样本随后已参与本轮全训练集探索，不能再次作为新的独立验证集。本轮使用全部 2754 条标注数据，三组随机种子分别是 20261031、42、20261101，每组 5 折；所有候选在相同划分下比较。

| 划分种子 | 上一版模型 | 本轮模型 | 提升 |
|---|---:|---:|---:|
| 20261031 | 96.369724 | 96.385016 | 0.015292 |
| 42 | 96.362623 | 96.375655 | 0.013032 |
| 20261101 | 96.370047 | 96.385044 | 0.014996 |
| 三次平均 | 96.367465 | 96.381905 | 0.014440 |

本轮平均出铁量 WMAPE 为 3.628459%，时长 WMAPE 为 3.607731%；MAE 分别为 19.507700 吨、4.619279 分钟。全部数字来自原始单位下的官方评分公式，未选择最好的一组划分作为总结果。

这些是开发模型选择估计，重复交叉验证不能消除结构选择偏差。按原始样本聚合三次误差后得到的配对 bootstrap 改善区间约为 [0.005274, 0.023932] 分，同样不代表平台得分保证，也不修正模型选择偏差。

## 二、最终方法

最终输出为以下两个预测器的等权平均：

1. **上一版稀疏耦合样条模型。** 其时长模型使用铁口、热风温度、全压差、风压比、炉喉温度及煤量/品位交互。铁量通过 `log(iron) - beta*log(time)` 进行标签重组，两支 beta 分别为 0.35、0.40。
2. **自适应平滑模型。** 每个主效应采用独立的二阶差分平滑惩罚，训练折内用近似广义交叉验证选择惩罚强度。煤量与品位的交互采用可学习的 `tanh(k*(z1-c1)*(z2-c2)+d)`；铁量耦合系数为 0.38。

模型只从传入的训练行拟合均值、标准差、结点位置、交互形状和回归参数。真实时长只用于训练标签构造；推理阶段使用预测时长。sample_id 只用于关联和导出，行顺序不作为特征。无外部训练数据、预训练权重或在线推理调用。

自适应模型是两阶段估计：交互形状先在固定背景样条下拟合，再为最终主效应选择平滑强度。内部 GCV 的自由度是条件线性模型的 trace(H)，没有额外计入交互的四个非线性参数；外层五折验证覆盖了完整训练过程。本版没有将内部 GCV 数值作为最终精度证据。

## 三、环境与数据

需要 **Python 3.11+**，本次使用 Python 3.12.14。CPU 即可，无需 GPU。固定依赖见 requirements.txt，运行仅依赖 NumPy、Pandas、SciPy、scikit-learn、joblib、threadpoolctl。

在本工程目录执行：

```bash
python -m pip install -r requirements.txt
python prepare_data.py "半决赛V2(1).zip" --output data
```

也支持直接传入官方两个内部包：

```bash
python prepare_data.py semifinal_v2_train.zip semifinal_v2_test.zip --output data
```

解压程序只提取已知文件，忽略重复副本，核对官方 manifest 的大小和 SHA256。原始比赛数据未重复放入本工程。

## 四、复现验证、训练与推理

复现三组五折验证：

```bash
python run.py validate --data-dir data --output-dir outputs
```

从全部 2754 条记录重新训练并生成提交文件：

```bash
python run.py train --data-dir data --output-dir outputs
```

直接使用本工程附带的已训练模型：

```bash
python run.py predict --data-dir data --model outputs/model.joblib --output-dir replay
```

训练后的模型已经保存；加载后重新预测的 CSV 与交付 CSV 逐字节相同。本版结果 SHA256 为：

```text
0b49097d4f3f942cf4f9cb011fe539ce15871e12331ac26df36990d83ef193ae
```

本次两线程环境中，完整拟合约 0.194 秒，548 条预测约 0.0152 秒。该值不含解释器启动、读写文件或安装依赖，只作当前环境参考。模型文件约 317 KiB。

## 五、文件说明

- `model.py`：唯一最终预测器及等权平均入口。
- `baseline_model.py`：保留上一版构造，作为当前模型的一个组件。
- `adaptive_gam.py`：逐主效应自适应平滑和铁量/时长耦合。
- `interaction_model.py`：煤量/品位低参数非线性交互。
- `config.json`：固定参数和验证种子。
- `run.py`：验证、训练和预测入口。
- `prepare_data.py`：原始官方数据包提取与校验。
- `outputs/model.joblib`：已训练模型。
- `outputs/result.csv`、`outputs/teamname_bf_tap_predict_semifinal.zip`：本版预测及提交文件。
- `outputs/validation_metrics.json`、`outputs/repeat_oof.npz`：验证指标及三次完整折外预测。
- `outputs/submission_check.json`、`outputs/reproducibility_check.json`：格式与重载一致性记录。
- `outputs/optimizer_diagnostics.json`：完整训练的平滑优化收敛信息。
- `research/`：本轮主要方向的实际试验指标，未把失败方向加入最终模型。
- `docs/technical_report.pdf`：与本轮模型一致的技术报告。

研究记录中的 `baseline` 通常指第一轮最终模型，并非官方 HistGradientBoosting 基线；应结合各文件的比较范围阅读。

## 六、提交与下一步

上传评测使用 `teamname_bf_tap_predict_semifinal.zip`，将文件名前缀 teamname 替换为真实队名即可。内部只有根目录 `result.csv`，列名严格为：

```text
sample_id,pred_tap_iron,pred_tap_time_len
```

548 个编号完整唯一，预测为非负有限值。不要把本工程压缩包误传到预测结果入口。作品材料应对应平台最高分的模型版本，并按官方要求填写真实团队信息。

目前仍没有本版平台回分。96.6 对应两项 WMAPE 平均不超过 3.4%；本地重复交叉验证尚不满足这个条件。需要主办方对隐藏的 548 条样本实际评测，才能确认是否达到目标。残差分析显示较明显的乘性扰动，但无法严格证明任何理论得分上限。

数据口径依据官方包内 SEMIFINAL_GUIDE.txt。通用评分与提交规则见 https://www.aicomp.cn/tracks/tracks-6/4177.html ，半决赛通知见 https://www.aicomp.cn/notice/notice-4/5540.html 。预测结果截止北京时间2026-11-01 20:00，作品材料截止2026-11-02 20:00，具体以官方最新通知为准。

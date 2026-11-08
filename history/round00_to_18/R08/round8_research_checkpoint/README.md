# 第八轮研究检查点（六组开发划分改善，仍未达96.5）

第一阶段候选三折均分回落，未晋升。继续加入非线性工况几何修正后，最终版本的六组开发划分都高于第七轮。没有提交平台，没有覆盖已取得官方96.5016的文件。包内预测只用于研究，不作为达到目标的提交包。

## 实测成绩

| 划分 | 种子 | 第七轮 | 第八轮实验候选 | 变化 |
|---|---|---:|---:|---:|
| 5fold | 20261031 | 96.423594660 | 96.433139631 | +0.009544971 |
| 5fold | 42 | 96.415764221 | 96.421729872 | +0.005965651 |
| 5fold | 20261101 | 96.422157768 | 96.426079093 | +0.003921325 |
| 5fold | mean | 96.420505550 | 96.426982865 | +0.006477316 |
| 3fold | 20261031 | 96.404210526 | 96.407863994 | +0.003653468 |
| 3fold | 42 | 96.401461522 | 96.403862421 | +0.002400899 |
| 3fold | 20261101 | 96.412606488 | 96.413472658 | +0.000866169 |
| 3fold | mean | 96.406092845 | 96.408399691 | +0.002306845 |

## 方法与评价范围

本轮按 Dream-RSI 历史回放和 RRSI 分支筛选/剪枝的思路，适配实验编排。不是原论文完整智能体系统的复现，也没有受控实验能证明这些搜索机制本身提高了本题精度。详情见 `round8/method_notes.md` 和 `round8/results/history_replay.json`。

三组五折用于选型及步长搜索；最终几何组合冻结后才运行它的三折复核，但此前第一阶段的三折结果已查看。所有六组划分都是先前反复使用的开发数据，不是独立测试集。单个预测器的标准化、曲线与修正模型只使用相应训练折的特征和标签。编号、行序及隐藏测试标签不进入预测器。

新候选是在第七轮上新增三个响应函数修正（步长-1.2、0.7、-0.8），再加入高斯分位变换后的8维Isomap坐标上的Matérn残差核（步长-0.5）。整体误差按所有折外样本合并后计算 WMAPE；三个种子的分数再取平均，不是按折大小无权重平均 WMAPE。

## 文件

- `round8/round8_model.py`、`round8/warped_model.py`、`round8/geometry_model.py`、`round8/round8_config.json`：冻结候选。
- `round8/models/round8_model.joblib`：全量2754条标签训练的模型。
- `round8/results/round8_final_oof.npz`：全部24折的折外预测、真实值、编号与折编号。
- `round8/results/round8_research_predictions.csv`：548条研究用测试预测。
- `round8/results/round8_validation_metrics.json`：完整正式复跑指标。
- `round8/results/round8_experiment_catalog.csv`、`round8_experiment_summary.json`：已完成实验的全部分数目录与统计。
- `round8/results/*.json`：各分支配置、包括未采用分支的成绩。
- `round7_research_checkpoint/`：原第七轮包原样嵌入，保留依赖源码与原始CSV数据。

为了控制包大小，不含每个未采用候选的完整预测矩阵或训练缓存；保留最终候选、三个响应分支及最终几何修正的五折矩阵、完整分数日志和重建代码。实验变体数不是独立训练模型数。

## 运行

实际运行环境 Python 3.13.5；固定包版本见 requirements.txt。在本目录执行：

```bash
python -m pip install -r requirements.txt
python round8/predict_round8.py --output reproduced.csv
python round8/verify_scores.py
python round8/validate_round8.py
python round8/train_round8.py
```

`predict_round8.py` 只读取测试样本/特征与已存模型，不读取训练标签。`validate_round8.py` 从头重训全部24个外层折，再全量重训并导出预测，不依赖训练缓存。

重做探索先执行 `python round8/build_cache.py`，再执行相应 `*_search.py`、`repeat*.py`。不同分支独立运行；不要在复现冻结结果前重新执行 `freeze8.py`，它会重新选型并写配置。

本运行环境中重新加载模型得到的CSV与原导出逐字节相同；不同软件/硬件环境可能产生浮点末位差异。

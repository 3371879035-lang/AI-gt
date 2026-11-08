# 第九轮研究检查点：联合结构优化与明确区分的特征校准对照

版本：round9_joint_structure_20261031。
本轮目标未达成：三组五折、三组三折均分没有同时达到96.5。
没有提交平台，没有覆盖平台已确认96.5016的第三轮文件。
全部数字为本地开发验证；548条隐藏样本没有标签，没有本轮官方分数。

## 复跑结果

| 划分 | 第八轮 | 第九轮标准流程 | 第九轮特征校准对照 |
|---|---:|---:|---:|
| 5fold / 20261031 | 96.433139631 | 96.434330791 | 96.438682820 |
| 5fold / 42 | 96.421729872 | 96.424405082 | 96.427405917 |
| 5fold / 20261101 | 96.426079093 | 96.427955487 | 96.428836891 |
| 5fold / mean | 96.426982865 | 96.428897120 | 96.431641876 |
| 3fold / 20261031 | 96.407863994 | 96.411159359 | 96.419196024 |
| 3fold / 42 | 96.403862421 | 96.402581378 | 96.415696934 |
| 3fold / 20261101 | 96.413472658 | 96.413702529 | 96.415383538 |
| 3fold / mean | 96.408399691 | 96.409147755 | 96.416758832 |

标准流程只使用当前训练折的特征与标签。单独标记的特征校准对照，还使用当前验证折和548条官方测试样本的特征来估计坐标统计量及先验中心，从不使用其标签。因此这是不同的信息使用协议，不能混称为普通训练折内验证。

两套方案都从头重训全部24个外层折，未用缓存预测冒充重训。配置已在第九轮三折验证之前冻结。六组划分在此前多轮研究中用过；本轮模型族、温度和融合步长也通过五折折外结果选择。结果不是整个研究/选型过程的独立泛化评估。局部结构的选择和曲线拟合只用当前训练折标签。

## 这次实际做了什么

1. 回放已保存的第六至八轮实验目录，记录跨种子收益，剪去重复的低收益分支。
2. 为每个目标建立5组、每组6个候选非线性函数。通过共享Gram矩阵与批量小型线性系统，同时比较7776种有限结构；另测了WMAPE重排及结构更新后的非线性联合重拟合。
3. 实际运行120次混合整数求解。44次状态为在指定容差内最优，76次达到时间/节点限制，只能报告当前解和优化界。详情在solver_reports.json。
4. 独立建立两个目标共享支持集、原始尺度WMAPE目标的MILP。12候选中选至多1项时五个折都返回最优、gap为0，但其最佳测试步长在筛选五折上仍低于第八轮。这个证书只约束对应训练折和限定候选类，不是隐藏测试分数或比赛可达分数的上界。
5. 测试低秩交互、离散幅度与宽度、递归结构编辑，以及原始尺度误差选择。多数没有稳定收益。最终标准流程是铁量结构联合重拟合修正与时长结构加权平均修正；步长分别-1.5和-0.5。

Dream-RSI/RRSI仅用于启发搜索策略（历史回放、编辑约束、访问记录、分支剪枝），没有复现原论文完整智能体系统，没有训练外部模型权重，也没有受控实验能够证明它提升了搜索效率。没有实现或声称实现ETH/3-SAT论文算法。

## 文件

- round9/models/round9_model.joblib：已经全量训练的模型，同时含标准与特征校准两种推理模式。
- round9/round9_config.json：冻结配置。
- round9/outputs/result_inductive.csv：548条标准流程研究预测。
- round9/outputs/result_transductive.csv：548条单独标记的特征校准研究预测。
- round9/results/round9_validation_metrics.json：完整指标。
- round9/results/round9_final_oof.npz：每条训练样本的真实值、折ID、每个划分下各模式的折外预测。
- round9/results/round9_experiment_catalog.csv：本轮配置/变体的实际成绩。
- round9/results/round9_experiment_summary.json：方法范围、结果、计数与未保留分支。
- round9/results/solver_reports.json：120次求解的状态、界、间隙和当前解。
- round8_research_checkpoint/：运行新模型需要的历史源码、配置、官方数据和验证记录，不含旧模型及训练缓存。

## 运行

建议Python 3.13，依赖版本与本轮实验一致：

```bash
python -m pip install -r requirements.txt
cd round9
python run9.py predict --mode inductive --output-dir check_inductive
python run9.py predict --mode transductive --output-dir check_transductive
python run9.py validate
python run9.py train --output-dir retrained --model models/retrained.joblib
```

默认数据路径是包内原始官方数据的转换结果。也可用 `--data-dir` 指向同样的 `train/`、`test/` 布局。输出包含sample_id、pred_tap_iron、pred_tap_time_len三个字段。推理不读训练标签；它只加载模型和测试特征。

重新研究搜索分支需要先 `python build_cache.py` 重建外层折缓存，随后运行对应 `*_search.py`、重复验证脚本和 `select9.py`。不要用搜索脚本覆盖冻结配置后再把结果当成原有复现。MILP有固定墙钟时限，换硬件后时间受限的当前解与求解状态可能变化；最终交付模型没有依赖这些未保留的MILP分支。

包内预测是研究检查点，不是宣称96.5达标的提交包，不建议为这次小幅收益消耗比赛提交次数。

## 参考来源

- Dream-RSI：https://www.dream-rsi.com/
- RRSI：https://github.com/google-research/rrsi
- SciPy MILP文档：https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html

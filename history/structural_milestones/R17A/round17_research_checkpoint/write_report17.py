from env17 import *
m=json.loads((ROOT17/'validation_metrics.json').read_text());repro=json.loads((ROOT17/'reproduction_manifest.json').read_text());train=repro['original_training_manifest'];a=m['mean_scores']['3'];b=m['mean_scores']['5']
rows='\n'.join(f"| {r['folds']} | {r['seed']} | {r['baseline']['score']:.9f} | {r['candidate']['score']:.9f} | {r['gain']:+.9f} |" for r in m['partitions'])
abl='\n'.join(f"| {r['folds']} | {r['removed']} | {r['score_without']:.9f} | {r['difference_full_minus_without']:+.9f} |" for r in m['ablation'])
text=f'''# Round 17：有限振幅后验、加性响应与历史分支修正

## 结论与验收口径

用户回传的 Round16 平台成绩为 **96.5499**，WMAPE_iron=0.034067、WMAPE_time=0.034934，548条；这是用户提供的评测反馈，本轮没有代为提交平台。Round17 平台分数未知。

主目标始终按种子 20261031、42、20261101 分别生成完整 OOF，再汇总 WMAPE，最后对三个种子分数取均值。不是直接平均各折分数，也没有用新的有利种子替换原有种子。

| 验证口径 | Round16 | Round17 | 增益 |
|---|---:|---:|---:|
| 三折三种子 | {a['round16']:.10f} | **{a['round17']:.10f}** | {a['gain']:+.10f} |
| 五折三种子 | {b['round16']:.10f} | **{b['round17']:.10f}** | {b['gain']:+.10f} |

三折距离96.45还差 **{a['gap_to_96_45']:.10f}**，所以二者同时达到96.45尚未完成。距离96.5仍分别差 {a['gap_to_96_5']:.10f}、{b['gap_to_96_5']:.10f}。五折原有三个种子的分数均超过96.45，新增确认种子五折也超过96.45；不能把这些结果改写为三折已经过线。

## 1. 同口径基线恢复

当前轮先从数据重训24个原有外层Round16模型，每个外层模型重新生成3个内部R8模型的OOF，即72个内层拟合。内部种子统一20261031。保存的预测与Round16更正后验证记录最大绝对差为0。参考依据是Round16最新validation_metrics.json及更正后的逐折记录，而不是旧报告中的初筛数字。

随后这些本轮新训的24个基线被复用于候选筛选和最终新模块拟合。复用已训基线不是再次重训基线，日志明确分开记录。冻结后新种子731923的8个外层和24个内层模型均从头拟合。

## 2. 冻结配置与确认

配置冻结时间见frozen17.json，其SHA256为 `{m['freeze_sha256']}`。新种子731923在冻结后使用一次；没有依据确认结果改变参数。

| 折数 | 种子 | Round16 | Round17 | 提升 |
|---:|---:|---:|---:|---:|
{rows}

八套完整分区的汇总成绩均提高。原有24个单折中{m['positive_development_folds']}个提高，新增8个单折中{m['positive_confirmation_folds']}个提高，并非每个折都提高。四种子均值为三折 {a['four_seed_mean']:.10f}、五折 {b['four_seed_mean']:.10f}，仅补充报告，不替换主验收口径。

新种子仍使用同一批2754条标签，不是新增独立测试数据。继承历史输入协议：部分坐标使用公开训练和测试的无标签特征，包括当前外层验证输入。这是传导式无标签上下文；所有监督拟合仍仅用当前训练折标签。样本ID仅用于关联和输出。

## 3. 最终保留的结构

### 3.1 时间主响应的有限振幅后验

保留已有的erf、tanh、ReLU、atan及喷煤量×品位交互响应。将部分曲线尺度限制在共享的简洁结构，系数使用间距0.005的局部离散先验。每个训练折的六个系数分别保留附近5个候选，共5^6=15625个联合候选，用该训练折的高斯近似似然进行加权平均。截距保持连续。

这不是直接把系数四舍五入，更不是使用外层标签选取每折参数。离散网格、共享宽度和最终步长是开发阶段选择的超参数；均值、协方差和后验权重来自训练折。该先验是对当前数据的建模假设，没有宣称已经恢复真实生成公式。

拟合时先扣除当前完整模型与参考曲线的差异，避免把已有修正重复解释成新的主效应。新模块输出相对参考时长的对数差d，再按历史0.38耦合形成铁量方向。

### 3.2 加性响应核，而非高阶交互核

在已学习的响应坐标上，逐变量建立中心化高斯核，保留一阶加性项。alpha=100，带宽1.5，训练信号为标准化残差正负方向。二阶、三阶乘积核并没有在本轮胜出。

### 3.3 与主响应近似去重的边际修正

对除精确冗余总压差外的输入建立训练折内秩变换及三阶边际基底，先剔除与已有响应坐标近似线性重合的部分，再用强岭惩罚alpha=10000拟合。仅保留时长方向，固定步长为-1。

训练信号使用内部R8折外预测与R8训练预测的差作为校正代理。它**不是完整R16的严格内部OOF**，不应把这个代理称作完全嵌套交叉拟合。完整R16内部OOF另有单独实验，见失败路线。

### 3.4 两个已有分支的小幅调整

铁量保留旧R12二元修正的0.25步长；时长沿Round16相对旧R8预测的变化方向再外推0.25步。这两个方向来自已训练的历史模型，不是新训练的独立模型，不算入新增算法训练次数。

最终固定式：

```text
log(p17_iron / p16_iron)
  = 1.5 * lattice_iron + 0.25 * additive_kernel_iron
    + 0.25 * historical_pair_iron

log(p17_time / p16_time)
  = 0.5 * lattice_time + 0.5 * additive_kernel_time
    - 1.0 * orthogonal_rank_time
    - 0.25 * log(p8_time / p16_time)
```

这些步长对所有样本统一，不根据测试ID或真实测试值调整。负步长的有效性仅是开发验证结果，不解释成工艺因果结论。

## 4. 实际实验范围与失败路线

主要家族共370个配置：ANOVA核108，有限振幅后验72，低秩张量交互48，正交边际修正108，绑定振幅18，宽度剖面平均16。正则系数、信号变换、步长与同一Gram分解可能共享计算，不能将配置数说成独立完整模型训练次数。另保存历史预测路径回放、固定组合与嵌套权重实验。

高阶ANOVA/低秩张量没有带来有价值的增益。绑定正负振幅与扩大曲线宽度后验对最终组合的增量过小，未为了极小的开发收益继续增加模块。

在原有三折种子20261031上，真正嵌套地重训了9个内部完整Round16模型，以及27个内部R8模型，再从训练折内OOF学习多条历史分支权重。最佳候选仅96.4388921934，低于对应基线96.4393845580，没有保留。

同时做过直接使用开发标签的有限重加权诊断。其分数仅是乐观的同数据拟合结果，既不是有效验证成绩，也不是全模型泛化上限或求解证书；不用于最终目标验收。

本轮共享矩阵统计和真实研究历史回放属于工程实现；没有新增ETH、3-SAT、Dream-RSI或RRSI论文算法的完整复现或理论证明。

## 5. 冻结后的消融诊断

以下在配置冻结后仅做诊断，移除一个模块而不重新选型或重拟合其他模块；它是固定组合内的条件贡献，不能相加为因果归因。

| 折数 | 移除项 | 移除后均分 | 完整模型减去移除模型 |
|---:|---|---:|---:|
{abl}

有限振幅后验在三折上的条件贡献较大，支持继续研究小样本下主参数估计的方向；但尚不足以认定所有剩余误差都来自参数方差。

## 6. 不确定性

固定预测下2000次逐样本配对重采样，并将同一样本跨三个种子的误差差平均。增益的条件95%区间：

- 三折：{m['bootstrap']['3']['gain_95_interval']}
- 五折：{m['bootstrap']['5']['gain_95_interval']}

区间不包含重新训练、反复选型和开发集适应性的不确定性，不是隐藏测试集分数的保证。开发划分已经反复使用，配置选择并非完整嵌套。更不能把本地增益直接加在平台96.5499之上。

## 7. 复现证据

24个基线模型在本轮前段重训并核对，冻结后重新拟合所有24折的新模块；新种子的8折完整重训。最终回放相对筛选预测最大绝对误差为 {m['max_refit_prediction_difference']}。外层验证收集到的警告数为{m['warnings_count']}。

全量模型在两个独立目录分别从头训练，每次重新拟合3个内部R8及完整R16、R17。两份548行CSV逐字节一致，模型重载推理也一致。重新生成的Round16预测与原上传Round16文件逐字节一致。

相对Round16，测试预测的平均绝对变化为铁量 {train['mean_abs_change_vs_round16'][0]:.6f}、时长 {train['mean_abs_change_vs_round16'][1]:.6f}，最大变化分别为 {train['max_abs_change_vs_round16'][0]:.6f}、{train['max_abs_change_vs_round16'][1]:.6f}，均按原字段数值单位计算。

新CSV SHA256：`{train['prediction_sha256']}`。
用户回传的`answer_sha256`作为评测元信息单独保存，并未当作预测CSV的哈希。

## 8. 使用与包结构

```bash
python -m pip install -r requirements.txt
python run_round17.py predict
python run_round17.py train
python run_round17.py validate --rebuild --seeds 20261031 42 20261101
python run_round17.py validate --rebuild --seeds 731923
```

`predict`只重载；`train`重训全量及内部三折；`validate`默认复用已有逐折记录，添加`--rebuild`才重训全部基线及内部三折。`--reuse-baseline-cache`是研究加速选项，明确表示复用基线，不作为重新训练的证据。归档不含约787MB临时外层模型缓存，保留生成脚本、逐折预测、基线重建记录和完整依赖源码。

`outputs/result.csv`是正式格式结果；提交ZIP根目录仅有这个文件。`validation_metrics.json`和`reproduction_manifest.json`记录最终口径，所有筛选及失败结果位于`results/`与`logs/`。

**结论：本轮三折与五折都有可复现的提高，三折仍未达到96.45，96.5目标也未达到。Round17平台成绩未知。**
'''
(ROOT17/'research_report.md').write_text(text)
readme='''# Round17 research checkpoint

任务：synthetic_semifinal_v2，出铁量和出铁时长联合预测。

最终结果、选择边界和实验计数见 `research_report.md`、`validation_metrics.json`。
主验收：原三个种子的3/5折完整OOF汇总后等权平均。新种子仅确认，不替换主验收。

## 运行

```bash
python -m pip install -r requirements.txt
python run_round17.py predict
python run_round17.py train
python run_round17.py validate --rebuild --seeds 20261031 42 20261101
```

- predict：重载 outputs/model17.joblib，比较生成CSV与交付 result.csv。
- train：从公开训练数据重新生成内部三折R8，并重训R16和R17；输出保存至 outputs/。
- validate：不加 --rebuild 时复用已有validation逐折记录；加此参数才从头重训。
- --jobs 1 可降低验证时内存占用。

依赖源码和原始数据保存在 previous/ 的历史目录结构中，不依赖网络模型服务或隐藏测试标签。
训练/测试数据由原数据包按sample_id连接；sample_id不是输入特征。
部分无标签坐标用公开全训练和测试输入，是继承的传导式上下文；监督拟合仍局限在当前训练折。
临时外层模型cache未打包；需要回放筛选时先运行 python cache17.py。

## 文件

- frozen17.json：在新种子评估前冻结的配置及哈希。
- model17.py：最终模型；lattice17.py、anova17.py、additive17.py：新增模块。
- run_round17.py：训练、预测、验证。
- results/：所有本轮筛选、失败和复验数组，不应把其乐观诊断分数当成独立验证。
- validation/：32个外层折的实际标签、基线、候选预测和训练计数。
- outputs/：完整全量模型、548行预测、提交zip、训练与重载记录。
- reproduction_manifest.json：两个不同目录各自从头训练后的逐字节一致性记录。
- baseline_rebuild_evidence.json：24个开发基线在本轮重训并核对旧版本的证据。
- official_baseline_feedback.json：用户反馈的Round16平台96.5499；本轮没有新平台成绩。

开发集被多轮反复使用；新种子仍使用同一批2754标签。所有泛化表述以报告限定为准。
'''
(ROOT17/'README.md').write_text(readme)

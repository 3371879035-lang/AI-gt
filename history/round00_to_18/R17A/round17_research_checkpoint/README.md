# Round17 research checkpoint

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

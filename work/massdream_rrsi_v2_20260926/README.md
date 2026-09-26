# MassDream-RSI / RRSI inspired CPU research loop

本目录实现并实际运行“研究代理提案 → 4096 个有效程序变体 → 已实现历史回放 → 多岛真实训练 → 实测反馈 → 新代理提案”。它是半开放、类型化的研究程序实现，不声称是论文官方实现、任意 Python 自修改系统或 4096 次 LLM 调用。正式冠军仍由仓库 `CURRENT_BEST.json` 管理。

## 入口

- `HISTORY_DIAGNOSIS.md`：历史瓶颈及证据缺口。
- `AGENT_RESEARCH_LOG.md`、`agent_proposals/`：实际 Codex 研究代理的每轮输入来源、推理依据、提案与修订。
- `engine.py`：程序变异、去重、目标分量前沿、已实现历史回放、深度保护、停滞转向和配额。
- `learners.py`：六类实际学习器；含残差 MLP、字段注意力、随机 Fourier、局部回归、样条及历史教师残差。
- `run.py`：训练、折隔离、缓存校验、源代码版本保存、恢复、确认评估。
- `verify.py`：重建所有程序种群、抽查回放确定性、检查源代码与预测哈希和行成员。
- `evaluation/benchmark.py`：同候选折预算的首批控制器对照；不是完整递归搜索优越性证明。
- `PROFILE.json`：真实输入上的短程 CPU 测量，线性时间外推与完整实验时间分开。

## 运行

在本目录执行。依赖版本以每次运行的 `PROTOCOL.json` 为准。本次使用 Python 3.14.3、CPU PyTorch 2.11.0、NumPy 2.4.2、pandas 3.0.2、scikit-learn 1.8.0、SciPy 1.17.1、CatBoost 1.2.10。

```powershell
python -m pytest -q
python run.py prepare --out runs/new_run --workers 3
python run.py cycle --out runs/new_run --rounds 1 --workers 3
```

研究代理读取这一轮 `RESULTS.json`，将下一轮实质假设写到 `agent_proposals/round_01.json`，然后：

```powershell
python run.py cycle --out runs/new_run --rounds 2 --workers 3
python run.py cycle --out runs/new_run --rounds 3 --workers 3
python run.py confirm --out runs/new_run --workers 3
python verify.py --out runs/new_run
```

**CLI 本身不调用外部 LLM，也不需要 API 密钥。** 当前会话由 Codex 研究代理根据真实反馈写入提案；离开会话后，缺少下一批提案时 CLI 会明确停止，不假装持续自主生成。4096 个变体由可审计的程序变异器生成，真实只执行选出的少量配方。

修改控制器前必须保存当前 `source_versions/<hash>` 快照。已完成的轮次保留原代码与结果；明确指定 `--allow-source-evolution` 才允许在后续轮次使用新代码。不能在尚未完成的同一轮中换代码。

## 评估边界

输入只用当前 V2 的 2754 行训练样本及22字段。先固定75%开发行，再在其中做3折；25%行在方案冻结后用于确认。这些行在历史研究中被使用过，因此不能称为完全未被历史选择污染的独立留出集。匿名 ID 不作为特征，不拼接初赛时序表。

每折从训练行重训 V20Y，比较相同验证行。所有预处理和教师只读取该训练折。历史教师是重新训练的 V16 IMQ / pressure-Time 组件，3折 inner-OOF 与全训练折教师；不称为完整 V20Y 蒸馏。普通 teacher 管线和组件拟合次数分开记录。

旧历史导入含缺失的精确时序、父子或配方信息，标记 `historical_partial`，不伪造为可精确回放节点。官方回执只作为版本信息，不能成为隐藏测试逐行标签或训练目标。

保留冠军、避免泄漏与验证代码稳定，不等于要求每次探索不掉分。新谱系允许负根节点继续发展；同一目标的正收益可以保留为专家。但内部 CV、控制器测试和程序数量都不等于官方涨分。

## 交付与复现

完整运行图、基线模型、预测数组、4096程序种群和旧源码快照保存在已校验的研究ZIP中；Git直接收录源码、提案、结果摘要和报告，避免重复的大型JSON挤占代码审查。ZIP可以直接核验，不读取原电脑的绝对路径：

```powershell
python evaluation/verify_archive.py delivery/AI_gt_MassDream_v2_1_CPU_20260926.zip
```

原运行的PROTOCOL保留实际执行时的绝对路径作为证据。其他电脑开展新实验应使用新的`--out`目录，不能直接把旧路径当作本机缓存。全量研究记录及分数可由上面的ZIP核验器独立读取。

`export_candidate.py` 可按明确指定的已完成节点重新训练并生成仅含 `result.csv` 的提交包，写入 `official_score=null`，不会替换官方冠军。当前学习器接口按配方重训生成预测，不伪称已保存每个神经网络的权重。

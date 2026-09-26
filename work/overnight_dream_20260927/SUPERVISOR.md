# 今晚的代理监督协议（2026-09-27，北京时间）

用户已授权：本机资源允许范围内多进程训练，保留Attention深度探索，模型根据真实结果提出下一批，代理监督至早上。不要租GPU、调用额外收费API或自动提交比赛。当前官方最佳MDV2_TimeResidual 96.4825不可用本地分替换。

## 唯一工作目录与时限

仓库：`C:\Users\huani\.codex\worktrees\duration-ordinal\AI+钢铁`，分支`codex/massdream-v2`。不要切换到D盘有用户改动的主目录，也不要创建新聊天或新工作树。

研究目录：`work/overnight_dream_20260927`；Python：`D:\python\python.exe`。

今晚daemon独立截止`2026-09-27T08:00:00+08:00`；07:15之后不再接收新训练，08:00停止并保留未完成折，禁止续延到第二夜。06:30后优先冻结最终方案并确认，不再盲开新根。心跳最多每20分钟检查一次，不要用持续wait/循环工具占用推理。

## 每次唤醒先做一个短检查

在研究目录运行`D:\python\python.exe runner.py snapshot`，输出上限约2000 tokens。

- 若仍在训练且没有新完成批次：安静结束，不继续读整个聊天或循环等待。
- 若daemon死亡但还没到截止：核对`runs/night_01/DAEMON.json`的PID+创建时间和日志。现有孤儿worker由serve恢复，不能再复制启动同一任务。用隐藏窗口Start-Process重启serve并检查状态；只能操作本研究记录的PID。
- 若有未review完成批次：先读对应`runs/night_01/feedback/<batch>.json`、少量代表性`jobs/<id>/result.json`里的inner曲线，分析后才生成下一轮。
- 若已经08:00或任务有STOP：不训练；汇总并保存交付，停止当前心跳。没有新消息时不发送重复进度，出现有价值结果、故障、需要用户操作或夜间结束才通知。

## 真正的模型反馈与新结构探索

代理必须亲自阅读新结果并写`proposals/round_NN.json`，不能把预先固定参数表称作自我研究。提案使用首批相同schema，`round`逐增，`author=codex_research_agent`，记录实际模型/代理身份、当时可见证据SHA、每案hypothesis/expected_failure/success_diagnostic、parent_id、recipe。可用1或2个种子，首批7配方×2种子=14任务，不计作14结构。

至少保留两条Attention相关假设的探索名额：独立结构、教师残差、稀疏/显式变量交互、改变内层训练方式均可。首轮负分不杀全家族；连续2–3次修改无改进时，必须换失败解释/结构假设，而不是仅增加epoch。独立新根有名额，但不把预测离冠军远当成质量。

用`policy_replay.py`重放已完成同phase/seed历史（先`--help`确认CLI）。比较有符号候选进步、父子改进和不同资源策略，未知新方案收益保持None；不要把多个种子称为独立数据世界。回放只辅助决定下一批资源投入，不预测新模型真实分。

重点判断：

1. 训练与验证差距、inner曲线的形状、最佳epoch，而不是训练99分就算成功。
2. 原始模型/目标部署/teacher-only分别表现。epoch=0是未学到有效神经修正，不冒称网络进步。
3. 每目标与每seed变化；小幅负CV允许研究，大幅负且泛化恶化应改变机制。
4. 新负候选是否比自己的同划分同seed亲本进步。`best_candidate_delta`保留负数，冠军晋升另算。

允许代理在现有5类之外增加新的表示/损失/结构代码，体现开放的实质研究；但必须先等所有worker结束，保存旧源码版本，编辑新目录文件并做相关隔离测试，再排下一轮。不得在训练中修改源文件或旧冻结模块。不要用外层验证选择epoch：内层选择后全outer train重训；外层仅评估。不得使用test标签、匿名ID/行号伪造时序、汇总榜分反推逐行答案或外部数据。

## 批次发布与研究记录

从研究目录运行`D:\python\python.exe runner.py enqueue --proposal proposals/round_NN.json`。它会验证recipe、去重、保存源码快照、冻结批次，再发布队列；daemon自动消费，内存和CPU动态决定并发。

首批schema见`proposals/round_00.json`；神经schema由`neural.validate_recipe`严格验证，结构schema由`structural._validate_recipe`验证，depth语义以各模块为准，不能沿用旧引擎零基层数。未知字段会报错，不能忽略所谓改动。

新一轮至少记录一个有依据的结构/训练机制假设。源码改变时先独立单测/真实小烟测，不把烟测分作为正式胜出。控制有意复杂度，避免每次唤醒重写整个框架。

对已读批次写`runs/night_01/reviews/<batch>.json`，包括证据哈希、结论、待证伪假设、下一提案路径/哈希或停止原因，防重复处理。定期把源码、提案、精简报告和评价证据提交并push本研究分支；不要改main，不上传庞大重复快照，完整运行文件最终打包。

## 末轮确认与早晨交付

2026-09-27 05:05更新：开发已结束，FINALISTS.json已在确认前冻结，confirmation_r09全部完成。不得根据确认结果重开开发或改配方/种子/权重。先做runner.py snapshot短检查，再读取`delivery/EXPORT_STATE.json`（若存在）监督全量训练导出；独立控制器身份在`delivery/EXPORT_DAEMON.json`，脚本为`delivery/supervise_exports.py`。导出正常且没有新完成包时安静结束。控制器异常先核对PID+创建时间及`delivery/export_controller.err.log`；已记录worker可能继续运行，不能重复启动。控制器会恢复同身份worker，另有操作系统锁防重复，遵守07:15停新训练和08:00截止。完成包需核对ZIP、ID、正数、哈希及预注册两种子平均，再保存最终报告与完整研究ZIP。官方指针仍不改变。delivery/默认被忽略，源码及精简证据需显式git add -f指定文件；不得批量强制上传庞大重复文件。

06:30或研究已无必要继续时，从开发结果冻结最多三个结构不同的候选，写`FINALISTS.json`；官方成绩只作旧版本信息，不能参与隐藏标签训练。确认proposal指定额外种子260929/260930，并用`runner.py enqueue --proposal ... --phase confirmation`。该689行历史上已经用过，报告必须说明不是从未见过的独立留出集。确认结果不得再回流挑权重做新提交。

不要用固定“必须本地每折涨分”阻断激进探索；但明确标记泛化大退步，不能为了凑提交选明显过拟合版本。可用局部单目标专家。若发现值得提交的候选，另写导出脚本按冻结recipe从官方训练集全量训练推断322条，验证ZIP根目录仅result.csv；这不等于官方已涨分。若没有可靠候选，也要交付真实负结果与结构诊断。

08:00后：保存NIGHT_REPORT、源码/提案/训练曲线/预测/源指纹的完整ZIP与本地链接，push研究分支，汇报实际配方/任务/折数和最好本地差，不虚构99分/官方成绩。关闭本次心跳（优先automation_update删除或停用，并保留用户所需摘要）。本地daemon会自动释放临时防休眠，不修改系统电源计划。

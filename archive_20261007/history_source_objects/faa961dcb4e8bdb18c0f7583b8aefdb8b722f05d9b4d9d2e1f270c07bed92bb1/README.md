# 夜间多线结构研究

此次按用户授权启动本机CPU研究。历史最佳是MDV2_TimeResidual 96.4825；不会用本地验证替换官方记录。

首批研究代理生成7个结构假设，各跑2个随机种子和3个开发折。包括独立/教师残差Attention、加性神经主效应及明确交互对照、平滑压力交互、两类低维核残差。Attention不是因为一次失败被排除；这次增加训练内部早停、独立的正则配置、教师单独表现和泛化差距诊断。

模型基于训练内部划分选epoch后重新初始化、全外层训练集重训。常规输出包含inner曲线、训练拟合、外层原始预测、逐目标结果。外层评估标签没有传给学习器。旧验证行历史上已被用过，不能称全新独立数据。

`runner.py`负责可恢复队列、独占daemon、worker进程、数据/源码指纹、内存与CPU自适应并发、逐任务完成事件。模型不会在后台凭空自主出现：Codex当前聊天每20分钟通过心跳读取结果，有新完成批次才分析并写下一批提案；无事件时安静结束。电脑须开机，Codex须运行。脚本不调用付费LLM API。

`SUPERVISOR.md`是夜间交接协议；`HISTORY_AND_POLICY.md`是历史证据与研究原则；`proposals/`为实际模型提案。`policy_replay.py`只回放已观察历史，不把新方案假想分数当实测；负的候选进展与冠军收益分开。

从本目录执行：

```powershell
& 'D:\python\python.exe' runner.py prepare
& 'D:\python\python.exe' runner.py enqueue --proposal proposals/round_00.json
& 'D:\python\python.exe' runner.py serve
& 'D:\python\python.exe' runner.py snapshot
```

实际后台serve由隐藏Start-Process启动，日志在runs/night_01/daemon.out.log和daemon.err.log。截止2026-09-27 08:00北京时间；07:15后不接受新任务。daemon只临时请求系统保持唤醒，退出后释放，不更改电源计划。动态并行仅保留2逻辑线程及约2.5GB内存给系统，避免交换文件抖动；并发数由实际空闲内存和历史峰值决定。

该工作是Dream/RRSI启发的实验研究闭环，仍不宣称论文完整复刻或已证明控制器优越性。初始模型族有限，但监督代理可以根据诊断新增实现并测试；代码只能在没有活跃训练时修改。所有旧源码快照和失败记录保留。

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

# 2026-09-29 延续研究记录（恢复版）

本文件原始夜间协议来自 `repro_repo/work/overnight_dream_20260927/SUPERVISOR.md`。2026-09-29 延续研究统一使用 `D:\AI+钢铁`、Python `D:\python\python.exe`、冻结父 `T2_6seed_ProductTime`；禁止 RL、收费 API、云 GPU、自动上传和测试标签。比较口径是同父版本本地严格外层折 exact delta；平台收据仅作事后证据，不回流训练。Round 7-31 的详细配方、日志、曲线和 JSON 保留在本目录，文件名按 round 编号对应。

## 当前父版本和候选

- 冻结部署父：T2_6seed_ProductTime。
- 本地研究最优：R25 `0.5*MDV2 + 0.5*mean(6 base + rg12 seeds260957/260958 + ratio32 seed260960)`；相对 T2 base6 的 dev0/dev1/dev2 Time exact delta 为 `+0.002169931,+0.000943018,+0.002709892`。
- R25 包：[求放过_R25_RG12Ratio32_322_submission.zip](D:/AI+钢铁/求放过_R25_RG12Ratio32_322_submission.zip)；result SHA `30c15fb13181e323cbb03aadad739cd2753c64444757218e0130057a957e8e7a`；ZIP SHA `dd4078823b1cf26babaeb4412844dc09db4248182456ee2ecec6adaee12d080d`。
- 已知平台收据：用户测试 R25 得分 `96.5052`（Iron `0.035057`、Time `0.034839`）；用户此前报告 T2 得分 `96.5116`（Iron `0.035057`、Time `0.034711`）。R25 是本地研究最优，不是平台已知最优。

## Round 索引和结论

- Round7-16：d3/p4、Attention、log/relative、加权、方差门、bivariate、quantile、joint 等探索；均未形成三折稳健晋级。
- Round17-19：ratio residual、最小 epoch 修复、q32 shrink；出现正向均值或局部折收益，但均为混合折，未打包。
- Round20-22：recipe mutation、rg12 residual-gated Attention、新种子和 ensemble；rg12 有弱正信号但仍折间不稳定。
- Round23-25：rg12 双种子 + ratio32 新种子组成固定 portfolio；Round25 在本地三折全正，成为本地研究候选并完成完整导出审计。
- Round26：双 ratio32 组合混合折，未晋级。
- Round27：bounded log/relative、variance gate、conditional Attention；均未相对 R25 稳健提升；合法 ordered tap-event 源审计因匿名 V20 缺少 `reference_time` 且 ID 不可连接而阻塞。
- Round28：sample-level gate、orthogonal state residual；相对 R25 退步，pivot。
- Round29：regime residual 和 shared dual log residual；混合/明显退步，pivot。
- Round30：Anchor-to-R25 residual 诊断和 fresh ratio32 addition；未形成严格可晋级候选，且 Round30 不是严格 R25 residual，已标注协议修正。
- Round31：严格直接 R25 Time residual，seed260971 `bounded_log_ridge` delta `-0.000034831,+0.000588199,-0.000216138`，均值 `+0.000112410`，混合；seed260972 `bounded_relative_huber` delta `-0.000106290,-0.003515383,-0.007857903`，均值 `-0.003826525`，淘汰。无新 ZIP。
- Round32：T2 深挖线的逐行稳健聚合（trimmed mean、row median、MAD winsorized）实际完成。相对 T2 的 deltas 分别为 `[+0.000811469,-0.001071180,+0.000373051]`、`[+0.001664067,-0.003117686,+0.001364063]`、`[+0.001295989,-0.002752776,+0.000942094]`；三种均折间混合，全部不晋级。Iron 继承，确定性聚合的 train-to-outer gap 为 N/A，无 ZIP。
- Round33：短/中/长持续时间混合线首次运行只写出 dev0 的部分日志，随后中断，未形成有效结果 JSON；该半批不计入模型结论，待恢复源文件后重新以 Round33 独立运行。
- Round34：全新 sparse-lowrank Time-only Attention（pair-local rank-one value path + feature-conditioned sigmoid gate，width12/depth2）实际完成。seed260973 deltas `[-0.000673567,-0.003124325,-0.006067329]`，均值 `-0.003288407`；seed260974 deltas `[-0.000109120,-0.002883183,-0.005771333]`，均值 `-0.002921212`。两 seed 三折全负，Attention 结构 pivot，不打包。
- Round33 修正版：短/中/长条件持续时间混合实际完成。direct alpha=.25 deltas `[-0.178291241,-0.203036172,-0.257844540]`，alpha=.50 `[-0.630686472,-0.760627582,-0.826433966]`；parent-residual alpha=.25 `[-0.002517106,-0.003113221,-0.007279907]`，alpha=.50 `[-0.006388064,-0.008609314,-0.016242904]`。四个固定配方三折全负，pivot，不打包。此前同名冲突导致的半批日志不纳入结论。
- Round32：基于冻结 T2 的新逐样本稳健专家聚合表示（trimmed mean、row median、MAD winsorized），只替换六专家均值，MDV2 和 Iron 原样继承。trimmed delta `+0.000811469,-0.001071180,+0.000373051`（均值 `+0.000037780`）；median `+0.001664067,-0.003117686,+0.001364063`（均值 `-0.000029852`）；MAD `+0.001295989,-0.002752776,+0.000942094`（均值 `-0.000171564`）。均为折间混合，不能晋级；确定性聚合无可拟合的 train-to-outer gap，记录为 N/A；无 ZIP。

## 监控口径修正

`runner.py snapshot` 的 `batches=[]` 只表示 runner 登记表为空，不代表训练正在进行或没有手工研究记录。只有出现新的 proposal、真实训练日志、结果 JSON 和进程证据时，才称为新批次。当前 Round31 已结束，无活动训练进程。

## 平台收据边界

平台得分可作为候选事后排序证据，不能作为逐行标签、训练目标、校准输入或测试集反推来源。当前平台已知最高是 T2 96.5116；R25 96.5052 的结果已经写入本文件，仅用于纠正“本地最优等于平台最优”的误判。


## Round34（低容量 Attention 结构分支，2026-09-29）

- 新结构：`sparse_lowrank`，每个声明 pair 使用 rank-one value path + feature-conditioned scalar sigmoid gate；无 token softmax、无跨 pair value matrix。与 `product_augmented`、`bivariate`、`pair_attention`、`residual_gate` 不同。
- 训练：width=12、depth=2、Time-only，seeds `260973/260974`，dev0/dev1/dev2 外层折；T2 六个 Time 专家作为父对象，MDV2 和 Iron 继承不变。
- 相对冻结 T2 的 score delta：seed260973 `[-0.000673567,-0.003124325,-0.006067329]`，均值 `-0.003288407`；seed260974 `[-0.000109120,-0.002883183,-0.005771333]`，均值 `-0.002921212`。两种 seed 的三折均为负，全部淘汰；未生成 ZIP、未上传。
- 训练输出均 finite/positive，参数数 `2752`；Round34 证据：`round34_sparse_attention.json`、`round34_sparse_attention.log`、`ROUND34_PROPOSAL.json`。结论是该稀疏门结构在当前 T2 特征/父组合下没有泛化信号，Attention 分支应改变结构假设而非继续加宽或重复换 seed。

## Round33 duration-mixture branch (2026-09-29)
- Proposal: `ROUND33_DURATION_MIXTURE_PROPOSAL.json`; source `round33_duration_mixture.py`; result `round33_duration_mixture.json`.
- Structural hypothesis: fold-local short/mid/long duration tertile gate (`LogisticRegression C=.35`) plus three conditionally trained Ridge(alpha=40) duration experts; no test labels, platform scores, RL or ZIP. T2 six-expert parent refit on outer train; Iron inherited.
- Exact local Time deltas vs T2 parent: direct alpha .25 `[-0.178291241,-0.203036172,-0.257844540]`, mean `-0.213057318`; direct alpha .50 `[-0.630686472,-0.760627582,-0.826433966]`, mean `-0.739249340`; residual alpha .25 `[-0.002517106,-0.003113221,-0.007279907]`, mean `-0.004303411`; residual alpha .50 `[-0.006388064,-0.008609314,-0.016242904]`, mean `-0.010413427`.
- All outputs finite/positive, but every fold regressed. Direct mixture substantially over-shoots; residual mixture is closer but still negative. Pivot this exact mixture family; no candidate ZIP.

## Round35 — heteroscedastic quantile residual Time-only (2026-09-29)

Proposal/script: `ROUND35_PROPOSAL.json`, `round35_quantile_residual.py`; result: `round35_quantile_residual.json`. Parent is frozen `T2_6seed_ProductTime`, refit fold-locally; Iron inherited exactly. This is a new structural distributional edit: fold-local HGB quantile residual experts (q20/q50/q80), plus uncertainty spread gate and skew correction. It is not a scalar log/relative calibration. No test labels, platform score, RL, ZIP, or upload.

All four candidates were finite and positive but regressed on every held-out development fold (local Time score deltas vs T2):
- `q50_alpha025`: `[-0.008343922, -0.005810739, -0.001621929]`, mean `-0.005258863`.
- `q50_alpha050`: `[-0.019199338, -0.013336364, -0.005246354]`, mean `-0.012594018`.
- `hetero_conf_q50_alpha025`: `[-0.008094916, -0.005790047, -0.001145481]`, mean `-0.005010148`.
- `skew_qmix_alpha025`: `[-0.007965032, -0.004133569, -0.002117853]`, mean `-0.004738818`.

Round35 is rejected and this quantile-residual family should pivot; no candidate ZIP created.

## Round37 — segmented-state spline interaction root (2026-09-29 17:39)

A new non-RL structural root was tested against the frozen T2_6seed_ProductTime parent: fold-local six-base refit, then a bounded log-ratio residual GAM over six physically linked furnace variables (`air_volume`, `oxygen`, `hot_air_temp`, `furnace_throat_temp`, `air_press_ratio`, `upper_press_diff`). Two variants were evaluated: additive spline and within-linked-pair spline products. No test labels, platform score, RL, upload, or ZIP were used; Iron was inherited exactly.

- `spline_additive`: dev0 `-0.000456727`, dev1 `+0.000632702`, dev2 `+0.000068951`, mean `+0.000081642`, worst `-0.000456727`; train-to-outer gaps `0.005555/0.002542/0.004596`.
- `spline_group_interaction`: dev0 `-0.000594281`, dev1 `+0.000542545`, dev2 `+0.000148390`, mean `+0.000032218`, worst `-0.000594281`; gaps `0.005597/0.002606/0.004622`.

Both are valid finite positive outputs but mixed across folds and are not promoted or exported. Artifacts: `ROUND37_PROPOSAL.json`, `round37_spline_state.py`, `round37_spline_state.json`, `round37_spline_state.log`.

## Round36 — explicit sensor-group cross Attention (2026-09-29 17:44)

A new low-capacity Time-only structural root was evaluated against frozen `T2_6seed_ProductTime`: hidden states were pooled into named pressure, thermal, burden, and operation groups; each unordered group pair produced a symmetric value context gated by a learned query-key compatibility score. This differs from pair-local sparse_lowrank, token pair-attention, bivariate, product_augmented, and duration mixture. Two seeds (`260975`, `260976`) were refit fold-locally; Iron and MDV2 were inherited unchanged. No test labels, platform score, RL, upload, or ZIP were used.

- seed 260975 exact local score deltas vs T2: dev0 `+0.003400653`, dev1 `-0.000628060`, dev2 `-0.024682751`; mean `-0.007303386`; selected epochs `295/300/110`; 3073 trainable parameters.
- seed 260976 exact local score deltas vs T2: dev0 `+0.000745655`, dev1 `-0.001368151`, dev2 `-0.004803204`; mean `-0.001808567`; selected epochs `300/295/300`; 3073 trainable parameters.

Both seeds have a strong dev2 regression, so this group-cross Attention hypothesis is rejected and should pivot; no candidate ZIP created. Artifacts: `ROUND36_GROUP_CROSS_PROPOSAL.json`, `round36_group_cross.py`, `distribution_group_cross.py`, `round36_group_cross.json`, `round36_group_cross.log`.

# DeepSeek 与云端只读学习审计

本次发现两项应立即更新研究判断的事实：DeepSeek 的“未训练过的 689 行 holdout”说法与现存搜索代码冲突；云端早已完成两层三次样条边网络和遮蔽重建 Transformer 的真实负结果。没有发现足以据此新增训练候选的独立有效收益，也没有证据支持“所有合法方向已经穷尽”。

全部新文件只在本目录。未导入任何外来模型源码，未读 CSV/NPZ 原始目标，未反序列化模型，未训练、启动或干预任何本地/云端进程。audit.py 仅用 Python 标准库读取源码、文档及已公布 JSON 结果；EVIDENCE_BINDINGS.json 绑定 230 个文件的当前 SHA256、字节数和修改时间，AUDIT.json 完整解析这些 JSON，并记录 180 个曲线/trace 字段的位置、长度及端点。它不是独立重新计算预测或复验模型冷加载的证明。

## DeepSeek：实际机制与证据边界

现存 driver/dream_engine_v31.py 的 evaluate 仅执行 mask[va]=False，然后把 x[mask], y[mask] 传给 fit_predict。三个验证块之外的 HOLD 行因此属于每个搜索试验的训练输入。dream_holdout.py 后来确实重新训练在 DEV 上并评分 HOLD，但它的文档声称“no model in this run ever trains on”这些行与前述搜索源不符。重新训练阶段的划分合法，不会抹去候选选择阶段对 HOLD 标签的训练接触。因此 holdout.json 中 best0=4.567903494 相对 ctrl1=4.76982199 分钟，只能是已复用数据上的后验比较，不能升格为未接触确认集。

v31 ledger31.jsonl 有 93 条记录，最优来源为 seed2。源码 SEEDS[2] 已直接写入 width24/depth3、辅助分位数等手工配方；holdout 只取前两个 seed 作 control，没有把这个强手工种子本身作为匹配控制。不能把“最优是 engine_best0”当成自主结构发现超过同起点的证据。distribution_x.py 的预测网络仍是预定义 MLP/additive、产品交互与辅助分位数图，网络参数梯度学习与代理修改有限基因字段是两件事。

搜索器还有两处具体源级问题。v4 crossover 逐字段取 a.get(k,b.get(k))，对于完整 repaired genome 总是取父 A，rng 没有用于选择父来源。surrogate 存的是 A@coef（训练样本上的预测），util 却用它乘候选特征向量；行数与特征维度通常不匹配，异常被吞掉返回0。即便维度偶然相等，训练预测也不是待查询回归系数。因此无法从该代码证明真正的父代重组或 surrogate 引导采集。这里是静态源分析，没有执行未知代码或以修复后重跑获取新收益。

v4 的 33 条 ledger 最优来自 dream:mutate。其 reward 是各开发折分别在 .25/.5/.75 权重中挑最优，再求平均；build.log 固定共同 .25 后的结果较弱：solo MAE4.6814，pool4.6575，blend4.6435，改善约 .0140 分钟，而 trial reward 约 .0164。dev2 同一 .25 混合反而更差。POOL 本身还按相同开发标签过滤候选数组；这不是一个未选择总体上的确认试验。最终部署 ZIP 的构建/QA 成功是打包状态，未发现该 COMPL ZIP 的官方分数收据。RECEIPTS.md 中 E23596.5136 等只作为历史官方记录存档，未用于拟合收益规律。

v5 struct_axis.json 完整九项只支持其固定 spout/普通 both-target 配方停止。v4best_solo4.681351、spout4.789797、both4.878607 分钟；低残差相关的变体也没改善总体。它没有检验 C 当前的双私有流带符号跨任务交换图，不能用普通 target_scope=both 的失败代替 cross-stitch 实验结论。transductive_test.py 的 query-query kNN 平滑同时使用全 X 标准化和查询间耦合，不符合我们当前 query 不拟合/批次不变约束；不应直接移植。平滑失败也不能证明目标函数不连续。

v3 oof.log 的八种子平均 4.6567 分钟相对所用 T2loc4.6978，但 dev0 更弱、另两折较好；bag.log 在前述已接触 HOLD 上改善约 .0240 分钟。它们是复用开发证据，不能与我们的 W07 inner4.98994 直接按绝对数排序：划分、训练范围、父模型和聚合程序不同。DeepSeek 最新 ledger 提供试验级指标，没有完整逐 epoch selection/refit 曲线；记录粒度不足不能伪装成已读完整学习轨迹。当前源哈希也只绑定本次快照，不能证明每次历史 trial 当时执行的源码未变。

## 云端：真实已完成的邻近图

composed_spline_edges/model.py 实际是21数值输入→8隐节点→1输出，前后两层 learned cubic Cox–de Boor 边，加 SiLU bypass、共同 additive spline/linear skip、fit-only ridge 初始化、log/exp 正输出以及曲率/edge-group 正则。原试验三控制×两种子×三折×两目标，共36 selection 加36 own-refit。reports/summary.json 的 composed95.4978236，fixed_activation95.6027268，additive94.4036720，cached C06396.3040994；composed 的 Time MAE5.98561585 分钟。真实梯度/禁用样条诊断显示边机制活跃，但不抵消基准差距。REPORT 停止这一有限配方，没有提交或 full-data 候选。

当前 A 的 KAN 因而不能再称为首次执行此大类。它有明确不同的因果比较：first spline 零初始化、精确相同初始函数和固定零首层对照；16隐节点、Time-only、无云端 ridge additive skip，并采用不同支持/目标读出。当前试验可以检验这一新对照，但不是“过去仅试过固定 raw-field GAM、从未试过 composed learned edges”。已及时把这一事实发给 root，未修改或停止任何实验。

masked_representation/pilot.py 实际是 field token Transformer 的120 epoch mask-only重建，数值 Huber+spout CE，压力三字段联合遮蔽；随后共同 compact warm main 与零输出 contextual branch 共同训练两目标。masked96.1252136、scratch96.1384027、compact initializer96.2521701、C06396.3040994。三折均强制至少20监督步并选20，初始化 inner 反而更好；context deletion 比完整模型好，说明重建进步没有转化成预测收益，同时存在主函数漂移/强制训练损失。

我们的 VIME 则是 raw MLP、empirical column replacement、mask BCE 与 reconstruction、aligned-vs-row-shuffled hidden-mask 标签对照，cold Time 学习，允许父/零阶段赢。它不是这个 masked Transformer 的复刻，但遮蔽自监督未转移到标签预测的失败已是重要先验。不能把 reconstruction loss 降低当成 Time 有效表示。这里不建议以更多预训练 epoch 或换 seed 救旧图。

## 云端 8k 与“更新工作”

归档范围说明记录 snapshot UTC2026-10-02T13:41:38、完成13:46:25；本地接收核验记录完整22208原文件。这些接收/复制时间不是每个科学实验执行时间，也不是本次独立复核全部8GB归档。

table_episode_learner_20261002 下实际有 continuation_6000、continuation_8000 和 sealed_readout_8000，没有发现这个项目的更晚深度续跑目录。终态 RESULT_BRIEF 与 QUALITY_RESULTS/INNER_CHECKPOINT_TRAJECTORY 等仍是此前已审的8k固定两臂：repeat actual-only95.416276、multi95.406563，historical94.851725、94.930240。多任务6k后提升趋平，control退化形成8k表面接近；没有超过匹配 C063。旧 worker 死亡/独占执行无法确认的运输中断，被原报告明确保留；本次没有检查或接管进程，不能把归档 COMPLETE 状态宣称为当前 live process 状态。有限目录审计不声称整个云端以后绝无新实验。

## 可执行的两项学习决策

1. 记录并排除 DeepSeek 的失效证明链：不能把含 HOLD 训练的搜索称作独立 holdout，不能把未实现的 crossover/surrogate 叫有效搜索机制，不能将 per-fold oracle 混合收益当部署统一权重收益。以后若提出借鉴搜索控制器，必须先冻结正确的隔离世界、真实候选打分函数和同起点控制；本次不以修复旧搜索进行新训练。
2. 更新本地 completed-graph 覆盖，继续当前已授权的特定 KAN/VIME 对照时明确上述云端邻近负结果。新可检验问题是“精确初始函数与允许不训练阶段，是否改变旧云端的机制归因”，不是样条/遮蔽类别第一次出现。仅这个问题尚未知收益；不从当前审计增开第三个拟合任务，不以大类失败封死全部研究。

root CURRENT_STATE 的10:38:49Z快照是 ACTIVE_MODEL_OPEN_STRUCTURAL_FRONTIERS、32 formal完成、新官方分数为空；它不代表后来 KAN/VIME 的即时进程状态。全部对照都按各自原划分解释；官方、local/proxy、归档完成和当前运行分开。本审计完成的是源与记录学习，不是模型复现、官方合规认证或新增模型收益。

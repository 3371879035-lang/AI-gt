# 历史机制承接：两条独立建模起点

本文件是可执行结构提案及工程检查，尚未训练、尚无比赛候选。全部写入仅在本目录，旧目录和旧snapshot保持原样。根代理应冻结源码、协议、种子、机制臂及后续节点，再启动自己授权的CPU worker。

## 已直接阅读的历史事实

已先读 COMPLETE_SUBMITTED_HISTORY.json、ROOT_CAUSE_REPORT.md，再读10月1日和2日 FINAL_REPORT、REVIEW_45 和相应源码。

|历史身份|回执分数，仅历史归档|实际源码中的建模机制|
|---|---:|---|
|Dream-RSI V2/H002|96.3589|指定12个Iron/7个Time字段，log目标的加性样条趋势，CatBoost直接/趋势残差组合。不是pre-Dream V2/H001。|
|V13/H008|96.4345|Matérn32一维有限基底联合拟合log Iron/Time，Iron通过固定指数0.35与父Time联系。|
|V16/H011|96.4618|压力分解字段、三个指定Time张量样条交互、二阶差分惩罚；先改变Time再经固定1.5指数传播到Iron。|
|T2/H028|96.5116|多种子ProductTime专家组合；canonical runtime保留六成员及上游成员，拟合recipe和部署配方必须按自身fit重建。|
|T2W07b_TrainCal/H037|96.513|来自T2的专家扩展及fit内校准；同fold W07的19独立成员是当前比较父。|
|E235/H041|96.5136|多fit-local专家真实身体共同SAM更新，沿组合Time绝对误差训练；仍属近父路线。原三dev微正，另一训练顺序确认两折负。|

分数不进入配置、目标、损失、epoch或节点奖励。当前历史核查提供了可确认H041身份，因此10月2日FINAL_REPORT中的“此前最高96.5134绑定未解”不覆盖更新后的完整历史核查。

ROOT_CAUSE_REPORT 已用合法2065行开发标签验证：近父Iron完全相同，Time误差相关>0.998，区间覆盖低；不同模型有分歧但等权平均更差。REVIEW45中same-serving disjoint teacher committee也学fit而selection退化并选epoch0。故此处两个模型直接预测完整Iron和Time，不把父预测当初始化、残差、教师或可调输出权重。

## 路线A：经验正交交互曲面与函数层级

`history_models.py`，`line=surface`。起点是V13/V16可泛化的低维光滑函数，而非更深开放MLP。

先用当前fit的分位点建立每个数值字段的五维连续hinge基底；spout保持名义one-hot。12个预声明二元交互各保留完整25维张量曲面，不做CP低秩限制。把交互在当前fit上对所有主效应和截距回归，残差构成新交互基底，再冻结这次投影用于query。交互与主效应的fit经验内积近零，用于减少同一曲率在主效应和交互之间重复吸收。它不等于总体正交或因果识别。

主效应系数范数生成两字段门的乘积；任一字段主效应系数为零时，该字段参与的交互代数上严格关闭。此为系数层级约束，不声称选择一致性或非零函数贡献的严格统计检验。相邻hinge和张量系数平滑仅为明确的系数惩罚，不冒称精确Sobolev范数。采用正指数输出，但监督直接是原始单位L1/fit目标均值，即WMAPE相同的目标权衡；历史V16的log-Ridge和固定传播指数不复用。

必做机制臂（所有相同seed、fit、epoch预算和初始化顺序）：

- `additive`：同样主效应，交互门固定0，形成模型自身精确对照。
- `orthogonal_open`：正交曲面，门固定1，区分曲面表达与系数层级约束。
- `orthogonal_gate`：完整路线。
- `raw_gate`：同张量坐标与同projected-residual缩放，移除主效应投影；进入child前核查正交机制。raw基底与残差基底跨度可能相同，但约束、正则和优化路径不同，不能把收益解释成凭空增加表达能力。

不同于已有tensor_anova：该旧模块用神经单字段函数、anchor差及共享CP rank8的pair/triple组合；新路线是全秩预声明曲面、全fit主空间投影和主函数系数依赖门。不同于interaction_gp：这里没有边际似然或Gaussian输出，直接真实目标绝对误差训练。

pilot后必须读：fit/selection曲线、非零主效应范数、pair门大小、pair目标输出贡献及曲面开门控制。只有某机制相对自身精确对照改善且不是仅fit改善，才产生child。若正交有益但门退化，child改变层级约束的函数归一化；若门有益但曲面呈局部噪声，child改为自适应多分辨率曲面并保持粗基底。禁止只改学习率、seed、epoch上限来命名新结构。若相对W07差距仍大，结论是组成机制线，不生成提交件。

## 路线B：目标梯度穿过局部仿射解的邻域几何

`history_models.py`，`line=metric_local`。起点是条件局部函数，而非全局加性曲面。保留21数值字段和名义spout，学习对角尺度+八维线性embedding；连续softmax距离产生所有fit记忆行的权重。在query的embedding坐标原点做带ridge的局部仿射回归，输出局部截距。目标梯度必须穿过`torch.linalg.solve`到metric参数，训练自适应“哪些样本支持哪个局部斜率”。

这是明确的组合深化：旧local_polynomial.py的metric来自一次全局Ridge敏感性，局部IRLS之后不把query预测风险反传给metric；旧retrieval_models.py学习metric但输出记忆标签加权平均。新模型学习的局部仿射解对相同几何仍不同于常数读出，工程测试已证明。这不是宣称论文首创。

训练每行必须把自身记忆标签权重置零之后才解Gram/RHS。主pilot冻结`memory_fraction=1.0`，使训练和serving都使用同一fit记忆支撑；训练自身排除、外层query自然不在fit中。模型存的是本阶段官方fit的输入与标签变换，仅供合法推理；外层query标签从未作为memory。fit自身L1是leave-one-out诊断，不能当训练插值收益。

必做机制臂：`learned_affine`、`fixed_affine`、`learned_constant`；后续`fixed_constant`补齐2×2交互，以区别学习几何、仿射修正与二者共同效应。相同参数初始化、同fit、same-source memory、same seed。固定臂没有可学参数、epochs=1是实际完成的一次读出，不是父epoch0。

pilot后必须读：effective-neighbor分布、slopes范数、metric梯度、fit LOO/selection差、相同metric的constant/affine输出差。若learned_affine胜fixed_affine但大斜率导致query退化，child使用可微局部鲁棒IRLS，具体测试weighted-L1误差及梯度；若learned_affine胜learned_constant且支持太宽，child学习conditioned metric，而不是重扫温度。若所有learning臂只有fit改善，应剪掉本机制；不得以fullfit自己拟合的教师再验证修饰曲线。

## 根代理启动前必须冻结

1. `history_models.py`、`test_mechanisms.py`和worker源码SHA256；完整source_files必须包含实际依赖，当前模型除numpy/torch外无旧源码依赖。
2. data/dataset.npz SHA256、protocol.json SHA256、names顺序以及三dev fit/query索引和W07 parent recipe/文件哈希；按`experiment_worker.learning_calls`，selection调用可接受内selection标签，outer refit只给`selected_settings`。
3. 两条独立发现树根，pilot先dev0的各3臂（A：additive/open/gate；B：fixed_affine/learned_constant/learned_affine）；源码固定后单线程CPU执行。建议A max_epochs160、B max_epochs80，epoch>=1，耐心25。预算是运行约束，不作为结构变异搜索轴。
4. 实验内所有目标均直接预测，parent仅用于worker完成后的同fold比较；除parent指标外报告两个目标分差，不能Iron更差被Time微收益掩盖后继续称成功。
5. pilot相对自身机制对照与同foldW07结果出来后，先读selection曲线和机制诊断，再在发现树中冻结一个具体child。变异理由必须引用父实际数组/曲线哈希，反馈与奖励只来自本地合法fold。
6. dev0已经反复使用，不能称独立确认；dev1/dev2也是旧dev，只能称跨折探索复核。停止条件是失败机制剪枝，或截至北京时间11点不再启动无法完成的工作；本代理没有启动训练、daemon、后台服务或比赛输出。

## 工程检查与尚需训练验证的界限

`test_mechanisms.py`不调用fit_predict、不创建optimizer，仅随机张量前向/反向、排除mask、fit特征变换与save/load。10项通过不是科学结果；第10项使用与worker相同的未注册importlib模块名，并验证序列化无自定义pickle类。训练选择/refit主循环本代理尚未运行，根代理冻结后应先做限时pilot，报告其真实是否完成和曲线。model.diagnostics提供门、主系数范数、交互贡献、有效邻居和斜率诊断，曲线每10epoch保留一次，并附chosen-checkpoint诊断。

实际worker文件为`20261002_until22/experiment_worker.py`；所建议`worker_template.py`不存在，因此没有声称调用了它。模型模块具有相同fit_predict返回契约（model、prediction、train_prediction、selected_settings、curves）；HistoryModel支持save/load/predict(x,parent)。初始选epoch从1开始，不能把identity父预测当合格模型。

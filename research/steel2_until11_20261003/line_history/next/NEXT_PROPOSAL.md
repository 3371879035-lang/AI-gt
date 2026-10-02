# 从完整冷模型负反馈到合法强表示内部重组

当前新模块已完成接口、7项synthetic机制检查及根授权的真实阶段限时smoke，待根冻结正式机制臂。旧history_models.py、pressure_lad_child.py和snapshot均未修改。

## 六个pressure子代实际结果为何不足

已经逐条阅读C0/C1/C2在dev0/dev1的results，以及各目标selection/refit完整35步曲线。它们不能支持“更多算力即可改善”或“全部独立建模证伪”。

|模型|dev0 vsW07|dev1 vsW07|dev0 Iron/Time outer WMAPE|dev1 Iron/Time outer WMAPE|
|---|---:|---:|---|---|
|C0全字段凸物理LAD|−1.031066|−1.081658|0.046782/0.048953|0.045240/0.049363|
|C1历史目标字段|−0.582599|−0.607663|0.042487/0.044278|0.041281/0.043842|
|C2压力坐标|−0.626318|−0.616007|0.042534/0.045106|0.041518/0.043772|

三臂六运行的真实平滑凸fit目标都没有上升，floor触发全部0。没有把数值溢出、正数裁剪或训练未启动当算法结果。C0全字段的selection fit Iron继续降至约0.03、Time约0.0335，而外层远逊W07；其dev0 Time最佳prefix2步、dev1两个目标最佳prefix2步，扩大同基底求解量不是主要有据方向。

C1删去大量全字段函数后，两个fold outer明显优于C0，尽管某些fit误差更高。这支持当前全字段曲面的方差/无效函数自由度问题。C1 dev0选[8,3]、dev1[4,35]；dev1 Time仍在35步上限最好，因此不能声称所有目标都已经求到统计极限或完全排除求解预算。其Time训练0.04082/0.04060仍弱于W07本地训练约0.03686/0.03792，说明当前粗hinge与少量pair函数也存在有效表示不足。两种现象同时存在：全字段扩张更易拟合但转移差，受限表达泛化更好但仍丢掉强父有效信息。

C2总体两个fold都比C1差，dev1 Time仅微优但Iron更差，不支持继续扫描pressure坐标。闭合约束是真实输入特性，不能因此保证total/balance代替raw upper/lower能保留任务所需函数；变换同时改写了交互坐标，既可能改善条件数也可能失去有用函数。这里只否定该冻结pressure recipe，不能扩大为压力输入没用。

当前证据不能唯一归因标签噪声、缺失输入或分布移位；同fold合法强父显著更好，足以说明需要承接强表示及函数经验。新机制不再重扫弱曲面的knots、正则、epoch或seed。

## 合法缓存实际是13，而不是19

ROOT data/warm_experts/dev0、dev1的selection/refit manifest均有13个存储的Time专家。原系数和0.4276785714，代表W07中的一个子集，完整W07的19独立成员不是这份manifest。LIVE_WARM_BOUNDARY_AUDIT.json逐阶段重核了13份checkpoint/source/metadata哈希、ordered fit_idx、预处理center/scale与actual fit X、内train/stop包含于当前fit，manifest的fit/query顺序与parent predictions协议完全一致。

因此模块显式required_expert_count=13，所有settings/diagnostics均写full19_W07=False；不能凭借W07 parent cache反向装入其余六个fullfit部署权重。存储权重只来自官方本阶段fit行，合法性不同于外部预训练，且并非标签无关表示。

## 完整Time函数的内部消息机制

warm_full_function.py保留这些expert的实际backbone和median_head函数，将原正系数归一化为sum1，构成完整Time函数。训练目标直接是Time真值绝对误差，输出不读取parent Time，不生成parent+anchor delta。匹配父Iron仅作为另一个目标输出原样保留。这不是重构完整19W07或独立新Iron预测器。

每expert末层hidden仍保留原形状，在medianhead之前插入真实cross-expert messages。attention的13个query对应expert hidden，keys/values含13个expert hidden及全22官方输入的名义spout-safe context token。消息映射回每个原hidden的完整形状，medianheads和全部13个body共同在完整Time风险下训练。Lift初始0保证同初始完整子集函数；它不固定body，也不把变化再乘W07原0.4276子集系数。根smoke已验证完整函数发生运动。

旧warm_sharpness.py使用matching-parent加专家anchor差，以及predictions上的coupling；旧warm_convex_readout冻结hidden并拟合member/residual输出。本模块的缺口是hidden到medianhead之前的跨专家/全字段消息，加上完整直接Time函数的全部body梯度。没有把已有共同WMAPE训练单独包装为新机制。

辅助joint arm以正rate函数乘完整Time重构fit Iron，两个风险各以fit标签均值归一化。message_aux_detached同时detach Time与提供rate的token，确保辅助项不改变Time body梯度；rate和body独立clip，以免rate梯度改变公用clip缩放。message_joint保留真实梯度，使Iron监督改变完整Time函数及共享hidden。辅助Iron只用于fit监督，deploy Iron仍父；它不是新硬件物理守恒定律或可提交的Iron模型。

Iron/Time产品监督本身已在旧multiplicative_rate_supervision.py的冷projection函数上试过，本轮不是首创新目标；这里检验该组件在当前合法强hidden及完整Time函数上的转移，核心新增结构仍是medianhead之前的hidden消息。若joint未胜detached，归档其负结果，不以换学习率解释为下一结构。

## 五臂精确层级与冻结

- frozen_function：直接归一化13子集完整函数，所有参数冻结；epoch1是一次实际读出，没有父epoch0identity。
- body_control：全部原body/medianheads直接训练完整Time，消息和rate关闭。
- message_time：同body控制，加hidden跨专家与全字段消息。
- message_aux_detached：同消息，辅助rate只训练自身，不改变Time梯度。
- message_joint：辅助Iron产品风险的真实梯度穿过Time与hidden。

全部使用同source、原始13checkpoint、seed和初始化；不变学习率/epoch作为控制。synthetic检查证明body_control/message_time初始完整Time逐位相同、所有body与attention/context可收到梯度、detached辅助不改变Time body梯度、joint辅助改变梯度、parent Time无影响。正式根可冻结五臂dev0/dev1。

冻结源码依赖warm_full_function.py、model_common.py和根worker；runtime库numpy、torch及sealed官方distribution source所需threadpoolctl。每job还绑定根dataset/protocol/W07对照哈希及对应合法stage warm manifest SHA256。训练接口是实际worker.learning_calls的selection_y XOR selected_settings，返回model、prediction、train_prediction、selected_settings（含epochs）、diagnostics、curves。

LIVE_TRAINING_SMOKE.json的有限smoke由根明确要求：单线程dev0 selection2epoch，内部选择1，refit1，实际1376fit行，11.93秒；新Python进程加载模型对689query逐位一致，预测finite positive且Iron逐位等父。RSS起207.29MB、结束318.19MB是进程RSS，非峰值。它不是正式候选/独立留出验证，没有向根results或jobs登记新分数。synthetic报告与smoke的source_sha256均为cf401202db28f89bcb75007f2c7e520b9f8c557247e3b520b3551c27b0874bc4。

只有message_time相对body_control改善且跨fold方向可接受，才承接消息机制；只有joint相对detached在Time真正改善，才承接辅助监督。若full-function reconstruction本身弱于matched W07，不把子集内部成功当强父成功，也不通过少量parent融合权重找回分数。其研究价值需由完整强表示函数迁移及真实跨折机制证据证明。

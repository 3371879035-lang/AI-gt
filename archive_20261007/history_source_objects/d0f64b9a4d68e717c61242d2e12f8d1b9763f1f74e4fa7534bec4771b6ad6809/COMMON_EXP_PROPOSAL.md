# 状态与B06因果证据

这是已完成源码、工程测试及真实小smoke的结构提案，等待root冻结；没有正式job、daemon或提交件。B06_CAUSAL_REVIEW.json完整绑定六项结果与selection/refit曲线哈希，拒绝B06 source recipe，不扫rank、学习率或seed。

B06的frozen hidden与joint hidden在两fold均明显弱于scalar控制，并且fit本身弱。Time fit WMAPE为：scalar .033795/.034991；frozen hidden .038828/.039818；joint hidden .038786/.040168。因此不能仅称外层过拟合。Joint相对frozen的分差分别-.004879/-.025533，身体更新没有修复丢失的表示。

直接distribution源码显示原Time是13个`exp(log_center + affine(hidden))`的固定系数混合。B06同时移除原log读出方向、指数混合函数类，把每组176–416维hidden压到9轴，并clip标准hidden到±8；其保护轴针对当前fit Time标签ridge，而非原非线性函数。Warm LAD针对平滑标准化目标加ridge；最终训练为原始物理L1，两者并非完全相同的优化问题。

仅selection_train诊断：dev0/dev1原完整13函数fit Time WMAPE=.033351/.034980；B06压缩物理LAD初态=.037593/.039323；同9轴重建原logbranches再指数混合=.033996/.035866。压缩exp函数相对原函数MAE=1.027441/1.033131原始单位。这个诊断分别暴露压缩损失和物理线性输出的局限，但因不同初始化拟合目标，不能给各改动分配独立因果份额。未使用inner/outer query标签做初始化或压缩诊断。

# 选择的一个新结构边界

`common_exp_decoder.py`把真实13专家末层全部hidden连成2944维公共坐标，把旧log读出权重及logcenter代数迁入一个统一13分支的矩阵，保留原正指数混合完整函数。对加性专家正确迁入`1/sqrt(channels)`。公共坐标仅按当前阶段fit hidden的均值/尺度变换，不压缩、不clip、不按query统计。原readout系数只用于初始化，不是监督目标；训练读取本阶段真实Time风险。

初始矩阵为block-diagonal，每分支只读自己的hidden。新边界打开所有专家hidden到所有logbranches的off-diagonal连接，使分支能够联合利用别的完整hidden几何，随后由完整指数混合输出Time。13个正组合系数保持原manifest归一化值，不学gate，不添加scalar预测耦合MLP，不生成parent Time残差。

全部旧身体、旧medianheads及gapheads始终冻结。实际decoder预测只调用backbone和迁移后的统一矩阵；旧heads和logcenter在初始化后没有计算路径，工程扰动测试证明输出不变。固定身体使新试验只回答公共读出连接结构的贡献，不把再次身体训练混为新机制。

模型数学初态保持原13非线性函数，但float32原einsum与float64统一矩阵的运算顺序不同，不宣称与旧函数逐位一致。声明物理绝对误差容差0.001，四个实际fold/stage的fit最大误差为0.00002053–0.00002211，MAE约0.000004。三个新臂彼此的初态逐位相同，保存/加载要求逐位相同。

# 精确对照

- `EXP_F0_FrozenFunction / frozen_function`：相同完整函数与公共坐标，decoder固定，是固定函数控制，不是可学模型epoch0候选。
- `EXP_F1_BlockDiagonal / block_diagonal`：只开放对应专家到自身分支权重及bias；mask代数上保证无法产生off-diagonal连接。该臂承认重复已知独立head适配家族，作为精确控制。
- `EXP_F2_CrossHidden / cross_hidden`：与F1相同初态、身体、目标、optimizer、停止协议及每参数位移惩罚，额外开放全部hidden到全部分支。新分支参数立即收到真实物理风险梯度。

F1/F2的有效权重分别2944/38272，另各13bias。因此对照衡量增加连接与容量的整体效果，不称参数数量匹配或纯连接拓扑定理。所有臂完整13函数初态本身与19成员W07不同，原W07只供匹配Iron和比较，不把13冒称完整19。

# 历史覆盖范围

HISTORY_COVERAGE_AUDIT.json绑定六个实际源码及行标记：旧joint_experts及E235 warm_sharpness在输出级通过13scalar耦合和anchor差训练；warm_convex_readout用成员自身hidden拟合物理增量；expert_residual_gp利用warm hidden核拟合父残差；B05将低宽token消息lift到原medianhead前；B06改为9轴共同物理线性读出。新提案是函数保持的完整共同多指数读出与全hidden跨logbranch连通，不是给旧13scalar coupling重新命名。

这里仅说明已审核项目实现中的组合差异，不声称全球算法新颖、完整文献覆盖或泛化有效。此前共同误差及fit记忆不泛化的负证据仍适用；新表达能力不是收益保证。

# API与合法边界

与root worker一致的`fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y XOR selected_settings,callback)`返回model、prediction、train_prediction、selected_settings含epochs、diagnostics及curves。支持`CommonExpModel.save/load/predict(x,parent)`和未注册importlib模块序列化。

根注入warm_entries、fit_idx、query_idx；warm_scope验证ordered exactrows、checkpoint/source/meta三种SHA、inner训练/stop均只属于本阶段fit、原专家预处理统计对应当前fit X。每阶段均新建自己的身体和公共坐标。query只读固定坐标；inner query标签只选epoch，outer query标签从不传给refit。真实fit监督hidden不是label-free。父Time没有路径，Iron逐位保留父。

冻结依赖为common_exp_decoder.py、warm_scope.py、model_common.py，runtime NumPy/PyTorch/threadpoolctl及封存distribution source标准库。每job仍需requires_warm_experts=true，根绑定合法fold/stage manifest。FROZEN_COMMON_EXP_PROPOSALS.json提供三候选、source/test/smoke/audit哈希，状态只标提案测试，正式冻结由root完成。

# 检查与资源

COMMON_EXP_TEST_REPORT.json九项synthetic检查PASS：完整初始化、跨臂一致、旧头无路径、直接跨hidden梯度、冻结身体、blockmask、父Time无路径、fit统计、save/load及worker动态导入、selection/refit XOR。

LIVE_TRAINING_SMOKE.json实际调用root worker.learning_calls，单线程dev0 selection_train1100/inner276，2epoch选2，再refit1376训练2；689query由全新Python进程冷加载预测逐位一致。耗时5.44秒，RSS207.65→397.29MB，未测峰值。Time正且有限、Iron逐位等父，off-diagonal权重范数.036797，过程已exit0。这个smoke验证机制与工程契约，不报正式性能收益。

正式反馈应先比较F2对F1的fit/inner/query，再比较强W07；若只fit提升或cross对block两fold负，则剪掉该读出连通配方，不继续学习率/rank/seed扫描。所有dev已被历史使用，跨fold仅探索复核。身体保持冻结，后续是否开放身体必须依赖新真实证据，不在当前批混入。

# A1的压力坐标与物理LAD子代

状态：代码和9项随机代数/序列化检查完成，未调用fit_predict、未训练官方数据、未启动进程。旧history_models.py及snapshot未修改。

## 亲读反馈后的结论

读HIST_A0_AdditivePhysical_dev0、HIST_A1_OrthogonalOpen_dev0实际结果、selection/refit全部曲线及已保存refit模型，只读官方fit特征，不拟合新模型。

- A1相对A0，outer Time WMAPE从0.070196降到0.054128，Time目标贡献约+0.803415分；Iron从0.047548升到0.060274，贡献约−0.636279分，净+0.167136。两个target方向相反，不支持简单淘汰交互路线。
- A0 selection epoch10最好，至epoch35 fit风险从0.05639降到0.05373、selection仍约0.05967；A1 epoch15最好，至epoch40 fit从0.04737降到0.04258，selection波动。模型能继续拟合fit，仍不能判为“没给训练轮数”。A0自身fit 94.4103较弱，A1自身fit95.0648也远未记住训练数据，表达/优化均未排除。
- A1 inner94.9699，refit外层94.2799；两个阶段会重新构建当前fit基底及投影，这是正确隔离，但最佳轮数按相同epoch重放不保证相同优化步数/表示几何。不能把其外层退化唯一归因于随机性或投影。
- 原两个target的主/交互系数与偏置独立，没有跨target表示参数。公用总分checkpoint、全参数clip和预处理并不等于真实Iron-Time监督耦合。源码不支持把Iron退化描述成跨目标因果损伤。

读到的明确结构事实：dev0 fit中total_press_diff≈upper_press_diff+lower_press_diff，闭合绝对MAE2.7689e−7、相对MAE1.696e−9、相关约1−3e−15。原主空间108列，加截距后rank106；未知类别全零、onehot截距依赖、压力线性恒等式解释了若干冗余。非零谱condition约365.4，巨大包含零奇异值的condition不能当数值崩溃证据。交互query极值47.974、fit25.102；存在尾部扩展，但p99行范数45.87/42.60没有证明此为唯一根因。

## 一个子代，三臂拆分

模块：pressure_lad_child.py。family=`target_specific_pressure_coordinate_physical_LAD`。直接预测完整Iron和Time，不使用父残差、不加载warm、没有fullfit teacher替代。

独立物理目标函数采用线性曲面系数的平滑绝对误差加二次曲面惩罚，fit内是凸问题。IRLS每步检查实际该平滑目标不增加，必要时仅对fit目标backtrack。每个target在合法内部selection独立选迭代前缀，outer refit从自己fit的数据/基底重建并重放`target_epochs`，不读outer query标签。

输出正数floor固定为fit最小值的0.1倍，仅保证数值域；raw solver目标与floor后的输出目标不完全相同。曲线和模型诊断保留floor触发行数。若floor广泛触发，先判模型域/表达失效，不把裁剪称结构收益。

三个臂配置只改`arm`：

1. `solver_control`：全21数值字段、原12交互、原始upper/lower/total，同平滑物理LAD和独立目标checkpoint。相对旧A1改变了输出link、优化求解、checkpoint及名义参考列编码，是完整配方控制，不能称纯单变量optimizer实验。
2. `schema_control`：同solver，仅限制到历史V2的12个Iron字段和V16的9个Time数值字段；两目标都使用名义spout。Iron的四交互、Time的四交互都从旧预声明pair中保留，原始upper/lower/total。
3. `pressure_child`：同target schema及solver，Time的upper/lower/total换为total、无量纲balance=(upper−lower)/(abs upper+abs lower)、无量纲closure=(total−upper−lower)/abs total；Iron保留total，把lower改balance。Iron此时消费官方upper压力来组成balance，必须承认信息字段也改变。Time对应四曲面重写为coal×quality、total×coke、balance×coke、total×balance，这是坐标与对应函数组合的结构修改，不声称纯单标量变换效应。

schema_control→pressure_child保持数值字段数量、相同hinge数、相同曲面数量、求解/正则/迭代预算和checkpoint规则，区分原始压力函数与总量/分配表达。solver_control→schema_control隔离字段和pair数量收缩。旧A1仅作为研究父来源及W07比较旁证，不参与输出融合。

推荐根首先freeze三个dev0臂、seed261003（solver实际确定性、不以seed重复命名结构）、max_epochs35。不扫描regularization、smooth_absolute；源码固定默认值。本模块仅依赖numpy、torch、threadpoolctl，source_files只需pressure_lad_child.py及根worker；预估按0.85GB保守单worker占位，未实测官方规模峰值。

## 必须承接的机制证据

优先观察每target fit原始WMAPE、innerWMAPE、objective descent、target_epochs、floor count和raw预测最小值。若solver_control已显著缩小两target差距，说明完整优化/link/选择配方有作用，再看schema和压力相对同solver的净收益。若schema胜而pressure不胜，保留字段约束而剪掉当前压力表达；若压力Time有益Iron无益，不把整目标组合自动判好，后续需给Iron原坐标保持的单因素控制。所有改善都要重新看dev1/dev2旧dev，不能称独立确认或官方突破。

若平滑LAD下降、原始L1及selection同时停止改善，该节点的问题不是需要更多epoch。若客观下降失败或floor大量触发，先修数值/目标域，再冻结修正版；不得对同source失败曲线改写历史。若只有Time改善、Iron恶化，应按目标函数来源保存成机制档案，并证明完整预测器/组件转移后再推荐。

代表curves和result SHA256、模块hash在CHILD_EVIDENCE.json，根冻结必须绑定这份来源，而不是凭叙述制造祖先。9项synthetic检查不代表训练已完成或已有正分数。

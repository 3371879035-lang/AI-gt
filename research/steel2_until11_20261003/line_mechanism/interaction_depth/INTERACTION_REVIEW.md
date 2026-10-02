审计结论：停止把已完成的低秩交互图或固定表面子配方重做为新候选。交互监督边界仍可以研究；本次只保存源码／结果审计和一个尚未执行的精确头取证前提，没有实现、冻结、排队或训练新模型。

审计逐项重新核验了 36 个现代格式已完成结果及其 job、冻结 source 文件和 selection/refit curves，另外核验 9 个旧 spline 结果及其源／曲线。没有打开任何训练模型大包，没有加载数据标签。完整哈希与代表曲线在同目录 INTERACTION_HISTORY_AUDIT.json。audit_interactions.py 可用 D:\python\python.exe -X utf8 -B 重新核验。

E250 已经是“可学习字段函数＋低秩乘积交互”。固定 fit-X 分位数包经过每目标／每字段 GELU 主函数，主效应减去 fit anchor 后求和；独立的 tanh 字段因子减去 anchor 后，按 rank8 构成不同字段的二阶与三阶 elementary-symmetric 产品。两个阶数分别拥有可学习内部 factor_w/factor_b 和输出 factor_coeff。它不是固定 spline 张量系数模型；也不是经验正交 ANOVA。

E250/E251 共用相同 main hidden16、输入包、fit anchor规则、Time十字段 mask（含 nominal spout）、Iron二十二字段 mask、seed261002、未裁剪物理 L1、AdamW 超参数和 max240/patience35。E250 另增加全部二阶／三阶 CP 内部映射和输出系数。因此交互、额外容量和优化坐标共同变化，不能把结果单独归因于某个交互阶数或证明最优。两目标参数分别存储，但共用平均 WMAPE 选择一个 epoch，梯度范数裁剪也跨所有参数，不能称完整独立的目标训练控制。

| 历史对照 | fold | 加法 Time fit MAE | 交互 Time fit MAE | 加法 Time inner MAE | 交互 Time inner MAE |
| --- | --- | ---: | ---: | ---: | ---: |
| E251→E250 learned CP | dev0 | 8.3270 | 4.5479 | 8.7003 | 5.8236 |
| E251→E250 learned CP | dev1 | 8.2574 | 4.4252 | 8.9597 | 5.6147 |
| E251→E250 learned CP | dev2 | 7.8018 | 4.3295 | 7.8560 | 5.5948 |
| E256→E255 GP covariance | dev0 | 8.3937 | 4.2079 | 8.6234 | 5.5318 |
| E256→E255 GP covariance | dev1 | 8.4737 | 4.3613 | 8.7409 | 5.2558 |

E250 的 dev0 selection 在 epoch30 选择平均 WMAPE .0452707，随后到65 minibatch training objective .15048→.11163 而 inner .04527→.04784；dev1 在34选择 .0425053，到69 fit objective .14782→.11513 而 inner .042505→.043548。E251 也实际执行选择与完整所选 refit，并非没有训练。曲线中的训练数是加权 joint minibatch objective，不是已冻结同 checkpoint 的逐目标全 fit raw risk。旧 selection checkpoint没有单独序列化，保存的 model 是 refit 模型。不能从这些数制造 exact-head optimizer gap。

GP 对照使用另一种优化与函数类，也重现加法弱、交互较好的趋势。这使“全是 AdamW 没训好”解释更弱；但 GP 改变 kernel 容量和超参数维数，部分 L-BFGS-B 在45步上限终止，不是全局最优证书。所有 dev 均重复使用，完整交互模型仍弱于相同 W07。没有任意加法表达下界、不可约噪声或官方收益结论。

本轮 surface 实际由 B02_history 排队，不是 B01_mechanism 的 Attention 线：HIST_A0/A1/A2 固定 raw＋四 hinge、固定十二组 pair产品，fit-X 最小二乘投影去掉边际空间后只学习系数；hierarchical gate由 main 系数范数决定，并有系数粗糙度惩罚。B03 C0/C1/C2 的固定表面使用独立目标的 smooth-LAD IRLS＋quadratic，接受条件是 smooth risk＋penalty，并选择目标各自的迭代前缀。没有内部字段 basis 自适应，也没有 raw-LAD 全局头收敛证书。C0 同时换物理／exp link、求解器、penalty 和目标选择，不能称纯 optimizer control。

更早的 C041/C042/C043 已完成固定 spline 上的加法、低秩 pair factors和 attention-gated factors，并含 roughness/norm penalty；不少 fold选择0 mixture为旧 parent，这不能计为新函数获益。warm_convex_readout 的 frozen13 hidden＋LAD ADMM 已有；rational_equation 也已有固定 polynomial products、exact weighted implicit LAD LP与实际 ratio fit-risk 接受。旧 hinge_model 的局部自适应增长、交互与层级删除＋exact ridge refit也已有源码覆盖。本次对该 hinge 文件只读源，不额外声称已绑定其完整训练结果。

关键历史绑定：

- E250/E251 source aggregate：344cd5c1a8e3807b7ece930331844ed66c3aef14476d6202dd5c7e59b41a5735；tensor_anova.py：56a1088906bec3db68049447b297976e2c07ea1754a29e68da452993ebc67a7c。
- E255/E256 source aggregate：7a23506a396148fa1101ad1984dc9621a014c90a02a2b614b950b191f1bf1bbf；interaction_gp.py：0c871683ad68f929f0c697393bf74414994e77dfa38e4ac868489f57b29123ba；interaction_kernel.py：0e084a3dd95b104fcd956d7f68b58d937474b0f889d3b4939c63abcbd959c06d。
- B02 frozen history_models.py：0df0c1b4d47c3ab7a78f82c912e1e9592badf7c129f080a29d727081befa39fe；B03 pressure_lad_child.py：5bd87d2949bcc4f7576785b5e7450ec964b233037b764cee0125efe042df1113。

E255 的监督边界证据，可供 root 判断 Gaussian 与物理 L1 的失配：

- interaction_gp.py:62-66 与 model_common.py:16-52：只用 fit-X median填补、std缩放、z裁剪[-8,8]；n_bins0只有 raw numerical channel；mean用 fit category onehot＋unknown，kernel用类别相等关系。目标用 fit y median/std 归一化。
- interaction_gp.py:70-71：Ridge(alpha=1)先独立以 normalized y 的平方损失拟合 mean，GP随后拟合该 residual。mean没有与kernel共同按物理L1重估。
- interaction_gp.py:81-83 与 interaction_kernel.py:24-35：一维RBF协方差的distinct-field一／二／三阶产品＋WhiteKernel(.03,[.001,.5])，另加 alpha1e-6。每字段 length和每阶方差都用 fit-only Gaussian NLL L-BFGS-B max45学习。
- interaction_gp.py:72-79：目标是 Gaussian负边际似然 .5rᵀK⁻¹r＋.5logdetK＋n/2log(2π)，没有物理 absolute-error 或 rowwise percentage loss。
- interaction_gp.py:34-38：服务使用 ridge_mean＋k(query,fit)K⁻¹r，再 affine y解码。epochs1表示一次完整fit，不是一轮优化；inner labels不选择 kernel参数，refit重建统计和kernel。
- 本机当前 sklearn1.8.0 的 D:\python\Lib\site-packages\sklearn\gaussian_process\_gpr.py:305-312／353-368／450／592-620 已亲读，确认 negative LML、Cholesky、posterior mean和Gaussian公式。旧冻结源码未绑定该依赖digest，所以这里只确认当前API语义，不能称历史依赖字节重现。

这一 loss边界有真实源码依据；是否已有 robust、Laplace、Student-t或quantile的同核监督实训，由 root 的另一项审计判断。本报告没有把它称成新的交互图，也没有据此开训练。

唯一保留的后续取证前提（当前不执行）：在 E250 已序列化 refit模型的同一原 refit行上冻结所有内部 field/factor映射、preprocessor、anchor、mask、yc/ys，展开旧 GELU main hidden与旧二／三阶rank列，只允许旧 bias/main_w/factor_coeff作为线性头。用 float64 LP求每目标物理 sum|prediction−truth|/sumtruth 的全局头最优，保留 primal/dual、约束、stationarity、numerical rank、巨大系数／serving算术和backmapping检查；与旧头的实际 whole-fit raw risk严格同basis比较。没有新增 skip、field、order、rank、knot或penalty，也没有 epoch selection。原 prediction必须先重放。

未知 GAP仍然是可研究问题。若相同basis的精确头gap可忽略或病态，就停止 variable-projection候选；若存在稳定、实际可服务的gap，只能支持 root进一步考虑“精确头消去＋内部basis拟合”的机制，并保留相同 frozen-basis exact-head控制。未来可变投影每个 basis提案必须重解同头并按实际 optimized raw-fit risk接受，epoch只按原fit内部选择前缀，refit重新建统计。这样的后续机制未实施、未测试、未冻结、未训练，目前不构成候选。fit风险下降本身也不能证明 reused dev 或官方收益。

当前报告不要求暂停整个研究。它停止已覆盖图的重复，明确保存可检验的优化问题，并把Gaussian观测损失的监督证据交回 root。

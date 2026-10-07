# 自主决策：先辨认失败的作用路径，不认定父模型极限

状态是科学源码与有限诊断提案，不是已训练候选。当前新增实际 fit、官方目标解码、checkpoint load 均为 0。

我亲读 EPISODIC_ROOT_ENGINEERING_RESULT_REVIEW、EPISODIC_FIXED12_ROOT_ENGINEERING_RESULT_REVIEW、THROUGHPUT_CAUSAL_AUDIT_20261004、parent-world 实际结果、episodic 完整科学源，以及已有 after_episodic_fixed12_feedback 的四个科学文件。历史字节另存 HISTORY_BINDINGS.json。不是依据名称推测已完成历史。

最新竞争解释如下。

* 实现没有产生学习：这对两次 episodic 已被实际更新/VJP、fit 改善及八状态冷加载排除。没有保存最初参数 hash，不能声称额外独立核验了初始逐位相同；源内固定 seed/zero head 及共同 epoch0 输出支持声明的起点合同。
* 适应机制有效、只需多训或换 seed：adapted dev0 4.955274260 分钟劣 exact unadapted 4.954190180；锁12 dev1 4.733348561 劣 parent 4.711316955，而 fit 从4.881478125降4.851719517。这一固定机制和预算已 STOP。当前证据支持该配方未转移，不支持继续搜时钟来解释它。
* 修正方向没有泛化，或方向有用但终点跨越目标：整体 MAE 无法区分。现有 after_episodic_fixed12_feedback/transfer_geometry.py 已给确切 L1 判据；直接复用它，不创建第二份同类诊断。它不求最优 alpha、不缩放预测。
* 训练父与查询父的统计来源不一致：已确认 selection 的 A-OOF 父在733/734行上拟合，而 B 父在1100行上拟合；refit 的917/918与1376也不同。parent-world 同row变化约1.149/0.911分钟是真实描述性证据，但 size、membership、preprocessing、calibration、部分epoch共变。共同TR-OOF后的signed gap仍0.508分钟，简单全局offset不足；纯size因果未隔离。
* 父模型已达到噪声极限：没有独立不可约噪声估计、足够独立数据或完整竞争模型上界证据。实际失败集合不能提供这个结论。旧完整19、TabM、latent、NTK及共同排除教师都不能改名再提交；已读coverage源中的共同排除HEAD与D1，未冒称本轮重读了所有旧图。

我选择一个**联合且一次性**证据动作：已有冻结修正的 L1 geometry，加本目录新出的无目标 affine-origin sensitivity。episodic served raw Time 为 p+beta(X)*(p-center)+scale*offset(X)。因此在同X、同checkpoint、同prep下，父变化 dp 导致修正 raw 改变 beta*dp，整个 raw 输出改变 (1+beta)*dp。新 source 只计算这两个确切作用和 clipping 作用。它不接受 y，也没有指标/fit/calibration/优化API。TR-OOF_B 虽排除自己的 B 行，却依赖其他B标签，因此它只用于**不含目标的 retrospective output作用**；不计算该 alternate B 世界的MAE或泛化收益，不用于奖励或训练。

这个动作不会证明教师size根因，却能排除一个具体竞争解释：若 frozen correction 的父输入敏感性远小于它实际施加的修正，直接 serving-origin argument 放大不足以解释该修正本身的变化。残差监督的训练来源错位依然未隔离。若敏感性明显，优先做固定模型、合法exclude-query父的origin对应测试，而不先换更大的头。结果必须按量报告，不能事后设显著阈值。

明确的后续研究决策：

1. 若合法原始B上的冻结向量已非下降方向，拒绝这一向量的一切正uniform shrink救援；下一训练应改变监督的条件信息或父残差来源，不能只改幅度。不是拒绝所有父模型机制。
2. 若原始B方向下降但终点有害，只把跨越当描述性作用，不用B调alpha。下一训练若要研究幅度，必须把幅度约束写进训练目标并以同图对照及固定预算独立运行；旧parent-interval/lattice已做过，不能重名。当前没有新幅度配方授权。
3. 如果研究残差来源，下一**因果训练实验**必须在同修正fit行、同标签、同初始化/prep/clock、同查询父上只替换合法训练origin来源；这识别整个origin干预，不冒称纯size。若只能拿不完整13教师替代完整19，则不能启动为该命题服务的实验。当前没有可直接复用的完整19 current-fit保存证明，不为赶训练偷偷新增教师fits。诊断结束后我将据结果选择并写唯一实质监督源，而非保持诊断队列。

有限预算：一次root gate；最多两个现有selected模型load、每fold原fitX与B各一次forward，0 autograd/0 optimizer/0教师重训；原始B指标只用各自合法full-A父及已保存预测。新敏感性只消费X、cached parents和冻结系数，**不decode目标**。复用已有source/runtime/父边界证书，新增检查只覆盖映射、checkpoint选择和新代数，不重审4680项。完成即退出；不启daemon/自动提交/云任务。

吞吐证据要求降低准备开销：最近七pair中五个两臂fit合计不到7秒，最新source-ready→launch约248/283秒，八freshcold还含独立import成本。无法把这些间隔全算review，亦无法证明全天CPU闲置比例。应把本动作接到已审有限worker壳，仅新增小adapter；不是以加大失败训练来填CPU。用户关于研究方法有问题的怀疑合理，但唯一根因和父上限仍未得到证据。

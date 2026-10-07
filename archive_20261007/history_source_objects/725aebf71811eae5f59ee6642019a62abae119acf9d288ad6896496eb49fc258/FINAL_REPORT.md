# 高炉钢铁2结构研究交付报告（2026年10月1日22点）

本次研究已经结束：59个唯一模型配置、61个模型seed任务、177组模型×fold评估，另有10项父教师/表示准备，共71个daemon任务完成，0失败、0排队、0在训。177不是177次结构升级。最后全量候选部署也均在22点前完成。daemon于22:00:02按授权截止自然退出，没有强杀在训任务或干扰其他目录。

保留的官方最高仍是96.513；本次没有新的官方评测，也没有形成可靠超越父版本的本地证据。交付四个格式有效、可复现的弱探索候选，允许用户自行试交，不保证提升。排序依据本地重复开发集证据，不用官方成绩拟合或选模型。

## 四个候选及推荐次序

|次序|候选与实际结构|同recipe本地开发平均分差|补充证据|比赛结果ZIP|
|---|---|---:|---|---|
|1|C063_Bilinear：冻结已学专家身体，新增低秩双线性交互|+0.000987699|两seed六开发fold微正；两次历史确认−0.000934847/0|[ZIP](<D:/AI+钢铁2/releases/steel2_20261001_22/packages/C063_Bilinear/求放过_bf_tap_predict_round2.zip>)|
|2|C062_Attention：冻结已学专家身体，新增通道Attention|+0.000181604|单seed三开发fold；未另做该配方确认|[ZIP](<D:/AI+钢铁2/releases/steel2_20261001_22/packages/C062_Attention/求放过_bf_tap_predict_round2.zip>)|
|3|C064_AttentionPC：通道Attention与联合预测编码|+0.000158759|单seed三开发fold；未另做该配方确认|[ZIP](<D:/AI+钢铁2/releases/steel2_20261001_22/packages/C064_AttentionPC/求放过_bf_tap_predict_round2.zip>)|
|4|C093_TargetScoreTangent：训练目标LAD梯度选导数坐标，冻结身体后精确LAD|+0.000049368|单seed三开发fold；未另做该配方确认|[ZIP](<D:/AI+钢铁2/releases/steel2_20261001_22/packages/C093_TargetScoreTangent/求放过_bf_tap_predict_round2.zip>)|

C093三fold分别+0.000153486/0/−0.000005383，混合且极小。前三个epoch10/30/30来自原开发内部selection的预设中位数；C093启用决策来自原三内部selection [1,0,1]的中位数。全量部署未读取确认标签来调epoch、维数、正则或校准。候选改变Time列，Iron列保留原96.513父预测。

每个ZIP仅含result.csv，322个唯一编号及顺序匹配V2，预测全为有限正数。每个CSV均已在独立新进程从冻结模型再推理并逐字节核验一致。ZIP本身的压缩时间戳可以变化，CSV哈希才是预测身份。原最高分提交ZIP SHA256：7a73bdc3d2eac5054c211b63998e36b115f086b2364cd67c9bf45af7bfd7cd1b。

## 本地父比较的含义

测试与验证不混用。当前训练子集内重新构建七网络T2与W07的19唯一成员及fit内OOF校准。每fold分别排除外层query，epoch仅依赖内部selection。W07本地dev0/dev1/dev2父分为96.244330904/96.351509835/96.314140052；历史confirmation父分96.508874605，匹配T2为96.505293437。这些不是部署测试集或官方分。该历史确认已使用过，不能称未触碰留出。所有候选分差针对自身同fold、同recipe本地父。

## 为什么仍然陷入瓶颈

第一，新增自由度常学到训练集残差而未形成稳定泛化。B15实际Attention分支（记录名C067）dev0训练误差约4.638→4.605，但内部selection约4.996→5.039；增加训练阶段没有解决这个方向的泛化问题。深度、训练轮数或seed轮换不等于学到新结构。

第二，PC下降的是能量，下降方向未必对应最终WMAPE改善。B20同checkpoint的K1目标误差优于K3，虽然K3能量更低。随后真实改为Time-only和全过程方向监督：Attention全过程三fold均值仅+0.000072511，独立PC均值−0.001523602，仍未出现稳定收益。这不是据一次失败淘汰整个Attention/PC方向，而是特定学习机制的负证据。

第三，后期较好的改动位于单个已学专家内部，并保留原组合。该专家在W07组合中固定有效系数约0.0526786，局部改进被稀释；不能把这样的微小适配当作更换整个预测骨干。精确LAD、缺失官方字段bridge、sharpness优化、函数凸/仿射组合也进行了实际对照，未显示可靠收益。

第四，验证表示也存在教师容量与方差差异。本次将query表示改为三个内折教师分别归一化后的平均，保持训练OOF逐位不变。训练规模更接近，却仍无清晰收益；query平均三个教师与OOF单教师的方差差异还存在，不能说这个问题已完整解决。

上述证据更支持学习空间、目标与泛化问题；没有证明租GPU或单纯增加参数就能突破。下一窗口优先考虑同时改变多个专家可学习函数或训练真正独立的全输入骨干，并用同划分父做机制对照；不再仅缩放小残差或扫同一适配器参数。这里是下一步假说，尚未启动训练或承诺收益。

## 本次真实做过的结构和监督变化

两类冻结学习边界；邻域和名义spout残差；联合共享/对比因子与条件尺度；折内敏感性；直接加性/低秩样条与门控；联合密度/序数分布；当前训练子集专家函数与warm专家内部Attention、双线性耦合、联合PC；最终组合LAD监督；缺失官方字段桥接；sharpness两步优化；精确函数混合；教师容量匹配；PC全过程Time方向监督；head导数LAD及训练梯度坐标选择。每批的因果proposal、源码冻结、亲读反馈review、结果和代表曲线保留。B15命名C067/C068曾对调，以实际config为准；原记录不被改写。

## Dream-RSI/RRSI实际完成范围

Codex亲自读取反馈/曲线，提出实质不同机制并编写源码与测试，冻结后由本地daemon执行。exploration.py只用已观察历史前缀生成政策变异，回放后缀节点、进行预算/顺序/停滞约束，保留Attention和独立起点机会。最新账本60个探索/确认事件节点、9个政策候选、20次历史反馈更新；这些不是60个独立历史世界。

重要限制：本轮策略层最终保留原政策，实际参数编辑为空；代码的策略晋升证据门槛未满足。没有证明探索策略本身提升了未来搜索效率，也不是完整论文复现、任意自写代码或RL。不能将这个受限反馈循环宣传成已完成完整自主Dream-RSI/RRSI。

## 数据、边界和可复现证据

使用用户提供的复赛_train.zip（SHA256 ff2638023a5aeaba75c98caf6f462c9793f79b2824fece478bc502a295ce585e），2754训练行，22输入字段（含spout）及两个标签与隔离缓存逐值/顺序一致。复赛_test.zip（SHA256 fbd32a5f3c0568292821fd2974e10978bf262c73660abaebb6ea86e0f9a32eab）同时含旧/V2文件；本次只推理test_samples(1)/test_features(1)，322行。train/test编号无交集、测试没有目标列。用户确认官方下载来源；未冒称本次独立登录平台取证。

验证teacher和校准仅来自当前fit，不将全量部署模型用于验证；query标签不参与拟合、teacher、epoch或输出校准。无外部数据/预训练、官方回执拟合/奖励、测试反推标签、虚构时间/序列、逐行手改、RL、付费API、云GPU或自动比赛上传。累计66项工程/边界测试通过；模型推理逐字节复现仅证明工程一致，不能替代赛事方合规审核或从原始数据冷重训整个基础管线。本次基础T2全管线冷重训未重新执行。

## 交付文件与完整记录

- 四包及完整CSV/ZIP哈希：[DELIVERY_INDEX.json](<D:/AI+钢铁2/releases/steel2_20261001_22/DELIVERY_INDEX.json>)。
- 前三包冻结模型推理源码：[MODEL_REPRODUCTION](<D:/AI+钢铁2/releases/steel2_20261001_22/MODEL_REPRODUCTION>)；第四包：[TANGENT_MODEL_REPRODUCTION](<D:/AI+钢铁2/releases/steel2_20261001_22/TANGENT_MODEL_REPRODUCTION>)。独立进程命令见release README。
- 177组完整聚合结果：[RESEARCH_LEDGER.jsonl](<D:/AI+钢铁2/research/20261001_until20/RESEARCH_LEDGER.jsonl>)，59配置分区汇总：[MODEL_SUMMARY.json](<D:/AI+钢铁2/research/20261001_until20/MODEL_SUMMARY.json>)。
- 原始本地results、curves、artifacts、冻结snapshots、proposals、protocol及parent fit_trace均在本研究目录中保留。它们没有被作为新成绩发布。
- 数据一致性：[DATA_ARCHIVE_MATCH_20261001.json](<D:/AI+钢铁2/research/20261001_until20/DATA_ARCHIVE_MATCH_20261001.json>)；最终格式/哈希：[DELIVERY_VERIFICATION.json](<D:/AI+钢铁2/research/20261001_until20/DELIVERY_VERIFICATION.json>)。
- GitHub独立分支：[codex/steel2-20261001](https://github.com/3371879035-lang/AI-gt/tree/codex/steel2-20261001/research/steel2_20261001)。只发布本任务源码及精简聚合证据；不发布原始数据、行级标签/预测或模型大包，不修改其他工作树及Git索引。

本次到此结案，22点后未新开训练。本次自动监督dream-rsi-2已删除，不延长至下一夜。

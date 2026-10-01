# GrowNet 借鉴：改变逐阶段结构与优化路径

依据 [作者论文](https://arxiv.org/abs/2002.07971) 和 [作者实现](https://github.com/sbadirli/GrowNet)。本实现借鉴浅网络 boosting、前级隐藏表示以及全局纠正，不是论文逐项复现。

根阶段实际测得：TabM 分段多成员虽优于自身 single 控制，但仍三折弱于 T2，训练到选择集有明显差距。RFM 更新也弱于 T2，Student 似然没超 Gaussian。继续扫这些已失败路线的成员数、depth、种子不是结构突破。

新起点：浅弱网络逐阶段增长。每个弱网络接收原始 FIT 特征及上一个弱网络的隐藏表示，先学习当前集合未解释的 latent 残差；可选全局纠正再联合更新所有已增长浅网络。纠正不修改基础函数。GP 基础函数只由当前 FIT 重新训练，100 个固定更新，不读 selection，不能加载全数据冠军预测充作折内先验。

四个对照：FIT affine + stagewise；FIT JointKernel + stagewise；同 GP + full corrective；同 GP + 物理单位 WMAPE 平滑绝对误差 corrective。前三者用 latent MSE 学习，第四只改变全局纠正的目标函数。不是一次固定残差头，也不是样本门控。没有外部权重或训练数据。

基础 GP 学到的常数 Iron/Time 坐标只用于自己的预测 Time 解码，推理不使用真实 Time。真值只出现在 FIT 的残差监督与 loss。标准化、单位、GP 与 affine 全部只 FIT。selection 只选 stage；query 真值不进任何优化器。freeze 后的 `fixed` 是完整阶段数，固定每阶段 35 弱训练 epochs，加可选12全局纠正 epochs；全量重训严格完成相同阶段数与周期。stage0 是合法原基础函数回退，不当作新结构成功。

曲线记录 training/selection、训练选择分差、全局纠正改变的旧弱网络参数 L2、weak 学习与纠正目标。验证必须对同折同基础函数 stage0 比较，也要对真实 T2 比较。重用开发集不是新独立泛化集，不能因为训练下降或旧网络参数确有改变就推广。

工程测试只用生成的小数组验证过程，不纳入正式训练与比赛模型。实际后续训练和冻结由独立控制器执行。

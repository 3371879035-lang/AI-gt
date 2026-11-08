derived_source_softplus_v1 — 研究检查点，未提交平台

本轮得到小幅、可复现的改善，但没有达到本地96.45，也不能承诺平台96.6。
这是用户所给方案的派生版本，不是独立重发现。用户报告的平台96.5016属于原方案，不是本版本的新成绩。

一、完整OOF结果（不是单折最高分或折分数平均）
                  原方案       本版本
三折8675309       96.372451     96.376609
三折20261031      96.373287     96.376810
五折8675309       96.379341     96.382291
五折20261031      96.385016     96.388446

同一物理样本的重复种子预测保持在一起做配对行bootstrap，改善区间：
三折约[0.00155,0.00619]；五折约[0.00111,0.00535]。
这些区间只描述既有OOF预测的条件波动，不消除重训依赖、表示选择或反复研究公开数据造成的偏差。这里是固定模型的普通三/五折开发估计，不是全新独立终测或严格嵌套选择。

二、唯一模型修改
保留原50%旧样条集成、50%自适应GAM，保留耦合系数、强交互及其他GCV平滑参数。
仅把自适应TIME方程中air_press_ratio的B样条主效应改为：标准化线性项 + softplus(k*(z-c))。
k、c和回归系数均在相应训练折内，通过变量投影的惩罚最小二乘拟合；其余项的基、惩罚和交互保持不变。推理仍只使用特征和预测时长，sample_id不作为输入。

该字段的训练曲线诊断先显示：softplus+线性逼近误差0.000804，单tanh+线性约0.003690，差异大于子样本拟合曲线的波动；另外八个字段没有通过该门槛。
独立Mixed P-spline先测试了相同字段表示，点估计小幅改善，但三折条件区间跨零，未自动晋级；之后作为单独的派生节点，在用户框架中做了上述完整复核。
历史混合参数化研究与广义类别有重叠，具体家族代码不全，因此不声称所有函数压缩思路都是首次测试。
Dream-RSI/RRSI在本研究中只启发了本地搜索记录与候选筛选，不是新的回归估计器，也不是原论文算法的完整复现。

三、文件与复现
model.py：本版本预测器入口DerivedSoftplusRegressor。
shape_model.py：唯一新增单字段表示。
source_model.py、baseline_model.py、adaptive_gam.py、interaction_model.py、config.json：保留用户原方案组件与配置。
run.py：训练或固定三/五折复核。未加载joblib或外部模型。
oof_*：原始OOF、样本ID与折ID；metrics及bootstrap文件：实测结果。
reproduction.json：四套OOF逐项复现差异为0；两次完整重训CSV逐字节相同。
research_result.csv：全2754行训练后，对548条测试特征的研究预测，不是平台新成绩。

Python3.11或更新，安装：
python -m pip install -r requirements.txt

复核三折或五折（种子分别使用8675309、20261031）：
python run.py validate --data-dir /path/to/official/data --out-dir /path/to/check --folds 3 --seed 8675309
python run.py validate --data-dir /path/to/official/data --out-dir /path/to/check --folds 5 --seed 20261031

完整训练并生成研究预测：
python run.py train --data-dir /path/to/official/data --out-dir /path/to/replay
官方数据目录应包含train/与test/，无需修改模型代码。

本包是研究源码与证据包，不是比赛结果上传包；本轮没有创建提交ZIP、提交平台或建议用当前未达标版本替换平台最高分记录。

四、当前停止边界
仅一个字段通过表示门槛；其他八项没有新证据支持。新OOF中TIME残差与air_press_ratio的有符号秩相关接近零，各分组中位数符号偏差也没有明显一致模式。
因此没有继续启动针对该项的MAE调参或扩大函数库。目前证据支持的这轮搜索已停滞，没有仍在运行的试验；这不是96.45不可能达到的证明。

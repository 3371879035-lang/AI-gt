Round17 原训练标签与历史日志约束重建候选

固定已核对的保存版R16，重新拟合三个R17模块。
时长三个方向先由原训练标签学习，再联合满足原记录中的三个训练目标值。
最终回归系数仍用原训练标签计算。没有用原提交CSV拟合方向或系数。
这是新的重建算法；原R17历史源码尚未找回。
两次独立训练及模型重载的输出一致；与原96.5566文件的差异见model/comparison.csv。
平均差改善，最大差没有同步改善，因此保留上一版numeric_layout候选。

在本目录运行：
python train_round17.py train
python train_round17.py predict
python train_round17.py compare

model/result.csv为548行结果，时长原单位为分钟。
model/reproduction_check.json记录重训一致性及换算到秒的差值。

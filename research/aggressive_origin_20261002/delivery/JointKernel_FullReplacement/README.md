# 激进联合核全量替换探索版

本包用两个官方目标训练独立联合核模型，完全替换Iron与Time预测。仅用官方2754行训练数据，从零学习参数，未读取任何测试标签/外部数据/预训练权重或平台评分作训练信号。

新联合结构对其真实本地独立核父版本，三折平均提升0.263500691分；同划分对真实本地T2平均低0.055154289分。这是历史复用开发数据，不能当成独立确认或官方分预估。没有该ZIP的官方成绩；提交可能掉分。旧96.5134官方最佳包保持。

全量训练遵循三个折内已冻结配方：同一结构，epochs100/50/100，等权平均。100轮成员相同，因此只实际训练两个不同模型，两个100轮槽位共用模型；不能说成三个独立种子。没有掺入旧T2/C063预测，也没有人为放大残差。

## 环境与推理

需要numpy,pandas,scipy,scikit-learn,torch,threadpoolctl，CPU即可。默认源码位置可迁移，命令显式给出数据、模型和输出目录；无需原工作树。数据目录含官方train_samples.csv,train_features.csv,test_samples.csv,test_features.csv。

在本工程目录运行：

python -X utf8 -B code/export_full.py infer --data "官方数据目录" --models models --out generated_submission

输出CSV列sample_id,pred_tap_iron,pred_tap_time_len，322行。ZIP根目录仅一个result.csv。已完成离线新进程CSV逐字节重放。

## 从官方数据重训

python -X utf8 -B code/export_full.py train --data "官方数据目录" --models retrained_models --recipe-template models/FROZEN_RECIPE.json

程序校验官方训练CSV哈希，固定配方与种子后重训两个模型；不会重新选epoch或读测试特征。重训后用前面的infer命令将--models换成retrained_models。跨机器数学库可能产生浮点差异；提交的冻结模型可离线复现。

本工程包含代码、模型和聚合证据，不要上传工程包到比赛的结果提交入口。正式结果入口上传独立的求放过_bf_tap_predict_round2.zip。

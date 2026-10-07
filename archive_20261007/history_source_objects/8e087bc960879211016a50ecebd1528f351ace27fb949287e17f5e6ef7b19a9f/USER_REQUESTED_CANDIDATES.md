# 用户追加要求的三个风险候选

原22点研究已关闭，原“没有稳健候选”的结论保留。本次是用户明确要求提供初测成绩最高及其他候选之后的有限全量部署重训，不重启研究、daemon或自动监督。

排序：E235初测均值+0.002209；E217均值+0.001862，两正一零；E215均值+0.000983，两正一负。均对各自相同本地划分W07父，不能加到官方分数上。E235训练顺序确认两折负；E217/E215没有额外独立确认，不保证官方收益。

固定轮数只取原内部选择中位数：E235 1/16/11=>11；E217 1/0/3=>1；E215 1/37/57=>37，没有选最高外层折。后两者分别为pooled联合物理时间绝对误差与member独立监督，保留原源码冻结学习机制。仅在副本增加全量部署权限检查；原开发验证检查保留不变。

全部2754行官方训练数据，训练父基线每行排除自身标签与校准。测试特征仅在模型冻结后推理，未传给训练。13官方全量专家初始化仅用于部署refit，不拿它们评价开发集。铁列保持96.513父包原样。每个ZIP只有322行result.csv；全部三包内容不同，两个新包重复新进程离线生成CSV和ZIP逐字节相同。

E235模型在user_requested_E235/MODEL_REPRODUCTION；E217与E215模型在user_requested_more_candidates/MODEL_REPRODUCTION。后两者离线推理入口为run_requested_more.py --kit . --out 再现输出；不要使用保留的旧父run.py。导出训练脚本export_requested_more.py关联原冻结账本与父教师。冻结模型推理可独立运行。

本地提交位置与SHA：

- E235_WarmExpertSharpness_FullRefit
  D:\AI+钢铁2\research\20261002_until22\user_requested_E235\package\求放过_bf_tap_predict_round2.zip
  ZIP SHA256: 010e0e6acd4cf612dd646fa9c77d6196f9af3f22444b02a343c8891a15cd4d7a

- E217_CorrectedPooledControl
  D:\AI+钢铁2\research\20261002_until22\user_requested_more_candidates\packages\E217_CorrectedPooledControl\求放过_bf_tap_predict_round2.zip
  ZIP SHA256: 6a068fc87c4e39208af7db4a410eecc079e6c5cfa3cbf53113d709ba7feedc17

- E215_IndividualExpertSupervision
  D:\AI+钢铁2\research\20261002_until22\user_requested_more_candidates\packages\E215_IndividualExpertSupervision\求放过_bf_tap_predict_round2.zip
  ZIP SHA256: bfb3c963b2db27db475abe023db40ebefed77485e403c067c906c95394661098

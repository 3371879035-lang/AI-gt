本Git分支仅归档源码与配置。下列原完整交付说明中提及的模型、数据、PDF和CSV保存在本地完整包中，不随本分支上传。

AIC产业命题赛道 高炉铁次预测 半决赛作品材料

团队编号：AIC-2026-53177580
团队名称：求放过
队长姓名：张一涵
最高平台成绩：96.5566（历史原提交结果）

一、目录
AIC-2026-53177580-技术方案.pdf：技术报告，不少于3000字。
AIC-2026-53177580-复现情况说明.pdf：历史模型文件遗失、当前恢复范围及精度说明。
AIC-2026-53177580-模型文件/model.joblib：本次交付的单一重建模型。
AIC-2026-53177580-代码与数据/run.py：统一的预测、训练、比较入口。
AIC-2026-53177580-代码与数据/config.json：唯一冻结训练配置。
AIC-2026-53177580-代码与数据/requirements.txt：依赖版本。
AIC-2026-53177580-代码与数据/src/：R17实现与原R16模型的依赖代码。
AIC-2026-53177580-代码与数据/src/legacy/：基础计算图、原始训练和测试输入、R16底座权重。
AIC-2026-53177580-代码与数据/data/：便于阅读的合并训练表、合并测试表。
AIC-2026-53177580-代码与数据/实验记录/：历史验证指标及本次复现核对记录。
AIC-2026-53177580-代码与数据/outputs/：本模型重新生成的CSV。
AIC-2026-53177580-赛题结果文档/result.csv：96.5566对应的原提交CSV，保持原字节。

二、运行环境与安装
本地验证：Windows，CPU，Python 3.13.5。
在代码与数据目录打开终端，执行：

  py -3.13 -m venv .venv
  .venv\Scripts\python.exe -m pip install -r requirements.txt

下列命令中的python均指上述虚拟环境的Python；也可写完整的.venv\Scripts\python.exe。
主要依赖：numpy 2.3.5，scipy 1.17.0，scikit-learn 1.8.0，pandas 2.2.3，joblib 1.5.3，mpmath 1.3.0，threadpoolctl 3.6.0。
程序在导入数值库前固定常用矩阵计算线程数为1，无需GPU、网络或原研发机器绝对路径。

三、加载模型生成预测
  python run.py predict

默认输入：包内原始548条测试样本与特征。
默认权重：同级模型文件目录的model.joblib。
输出：outputs/result.csv。
CSV列：sample_id,pred_tap_iron,pred_tap_time_len。
铁量单位：吨；时长单位：分钟；两列预测保留10位小数。

外部合并输入表：
  python run.py predict --input data/test_merged.csv --output outputs/external_result.csv

表中需有sample_id及22列特征：
spout_no,air_volume,cold_air_press,hot_air_press,oxygen,hot_air_temp,coal_rate,humidity,gas_rate,furnace_top_press,upper_press_diff,lower_press_diff,total_press_diff,air_press_ratio,furnace_top_temp_avg,air_speed,furnace_throat_temp,pig,all_quality,consumption,fuel_rate,coke_rate。

四、从原标签重新训练R17三个模块
  python run.py train

输入：包内2754条原训练标签、原训练与测试无标签输入上下文、固定保存的R16底座、config.json。
重新拟合：分组有限曲线、二阶曲率、三次共享方向三个模块。
输出：outputs/retrained_model.joblib、outputs/retrained_result.csv、outputs/training_record.json。
训练路径不读取96.5566原提交CSV，不将原CSV用作监督标签，也不注入反求方向。
固定R16的三个模块重训，不等于R0至R17全部冷启动重训。

重载重训模型：
  python run.py predict --model outputs/retrained_model.joblib --output outputs/reloaded.csv

五、训练或预测完成后再比较
  python run.py compare --output outputs/comparison.json
  python run.py compare --input outputs/retrained_result.csv

比较命令才读取最高分原提交CSV，按样本编号和顺序逐行计算Decimal差异。
不提供隐藏测试标签，也不把输出接近性写作新的官方平台成绩。

六、当前数值复现情况
历史Round17原始训练源码和完整检查点未完整保留，当前实现由原R16、报告、JSON和输出离线诊断重建。
数值约定的筛选使用原输出的离线比较；训练方向与回归系数由原标签重新拟合。
本次交付固定为平均差最小的一份配置，只保留一套运行入口。
相对96.5566原CSV：铁量平均差2.186131386861314e-10吨，最大差2.9e-9吨；时长平均差1.738321167883212e-9分钟，最大差1.73e-8分钟（约1.038e-6秒）。
10位小数完全相同：铁量107/548行，时长26/548行，两列同时相同4行；并非逐字节复刻原提交。
两列统一四舍五入保留6位小数后，548/548行均完全相同。
按原回执每目标显示WMAPE加0.000001作为上界，使用三角不等式估计，总分变化上界约7.33e-10分。这不是新的官方平台实测成绩。
当前模型输出和从原标签重训三个模块后的输出已做一致性核对，详情见实验记录。

七、材料上传
将本根文件夹完整上传网盘，保持文件结构；确认分享可访问、链接有效。
在赛事“作品材料文件夹百度网盘链接”入口填写分享链接，并按平台要求附提取码。
本次仅完成本地材料整理，尚未上传网盘或提交赛事平台。

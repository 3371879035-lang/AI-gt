# Round16 synthetic_semifinal_v2 研究检查点

主结果与边界见 research_report.md、validation_metrics.json。目标是原有3种子的3折和5折均分都达到96.45；本轮仅5折达标。

## 环境与运行
```bash
python -m pip install -r requirements.txt
python run_round16.py predict
python run_round16.py train
python run_round16.py validate --rebuild --seeds 20261031 42 20261101
python run_round16.py validate --rebuild --seeds 914731
```

仅加载自己信任的joblib文件。训练依赖公开数据与本包源码，不需网络服务或外部账户。CPU线程设为1，验证默认3个并行进程；内存不足可以加--jobs 1。

predict为模型重载。train会覆盖outputs/中的模型和预测，并从头重训内部3折及全量流水线。validate若不传--rebuild，会读取validation/中的已保存结果；加--rebuild重训全部外层与内层模型。若只要重算已保存的指标，可以直接validate。

数据与旧源码在previous/dependencies/。previous/results中的Round15 OOF用于回放对照，不用于新折模型拟合。部分旧模型使用全部公开无标签输入估计坐标；监督部分仅使用各训练折标签。完整开发选型并非嵌套独立验证，新种子也不新增标签。

## 文件
- frozen16.json：在新种子确认前冻结的配置。
- model16.py、pair16.py、transport16.py、lowrank16.py、joint16.py：新模型。
- setup16.py、previous/：数据路径及历史依赖。
- outputs/model16.joblib、outputs/result.csv：已训练模型与提交数据。
- results/：所有初筛、重复验证、选择和逐样本预测数组。
- validation/：32个冻结模型的外层折结果与索引。
- validation_metrics.json：汇总、验证范围、条件重采样。
- reproduction_manifest.json：独立目录从头重训及CSV一致性。
- logs/：本轮真实运行记录。配置/步长版本不是完整流水线训练次数。

最终开发及确认验证的内层seed统一为20261031；此前94127的缓存回放另存historical_calibration_replay，不作最终验收。历史源码中保留了原研发路径回退，交付正常入口优先使用本包relative previous目录；独立目录复现已核对导入源位置。临时785MB外层模型cache未打包，执行cache16.py可以重新生成，复用前按索引/标签校验历史内层OOF。

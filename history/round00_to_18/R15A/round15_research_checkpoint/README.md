# Round15 research checkpoint

最终报告见 `REPORT.md`，分数与验证范围见 `validation_metrics.json`。当前未达到三折/五折均分同时96.45。

```bash
python -m pip install -r requirements.txt
python run_round15.py predict
python run_round15.py train --rebuild-inner
```

`outputs/round15_bf_tap_predict_semifinal.zip` 是548条预测的候选提交包；本轮没有官方回分。`run_round15.py validate` 可重新汇总缓存；从头重训前先移走 `validation/`，加 `--rebuild-inner` 可重训历史折的内层偏移。

所有旧代码位于 `dependencies/`；包内不依赖其他会话路径。实验初筛与选型使用了反复复用的开发划分，不是完全独立或完全嵌套的模型选择评价。

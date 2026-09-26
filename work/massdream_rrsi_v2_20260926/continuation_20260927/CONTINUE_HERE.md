# 从这里继续：教师诊断与分窗口 MassDream

**本检查点已完成，不要重建 M1、不要重跑上述已完成训练、不要重复索要计划批准。**

## 实际状态

先读 `CHECKPOINT.json`、`CONTINUATION_REPORT.md` 以及完整研究包中的 `continuation_runs/RESUME_LEDGER.md`。

代码基于实际可取得的 c9839d1 研究包恢复。用户粘贴的62/95测试断点不是恢复包实际源码；本检查点从恢复的54测试基线继续，最终92测试通过。当前执行器、教师校准和分窗口回放均有源码及失败/通过日志。

本检查点未改写冠军指针。所有本地数值对比都注明固定V20Y同折参考。

## 安装与复核

```bash
# Python 3.13.5，与本次记录环境一致。CPU版PyTorch可按官方CPU轮包源安装。
python -m pip install torch==2.10.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-continuation.txt
python continuation_runs/verify_continuation.py
cd work/massdream_rrsi_v2_20260926
python -m pytest -q
```

原工程 requirements.txt 是旧环境清单，保持历史不改；本检查点使用根目录 requirements-continuation.txt。依赖未附带离线轮包。

## 不要重复的事项

- 原始组件教师3折OOF、完整V20Y内层教师与旧确认折已缓存，读取时校验数据/源码/行集合。
- 首批16候选、分窗口修复后6候选都已完成，不是尚在后台运行。
- 原全局两次回放未访问新16节点的缺陷已经重现并修复；不再使用旧 REPLAY.json 排队，但保留它作诊断证据。
- 57诊断折、66搜索折及3确认，共126个真实评估；已有JSON/NPZ不得为了新路径再次拟合。
- 确认结果不进入新提案或回放历史。不得从已看过的确认指标再调系数并宣称通过独立验证。

## 下一批入口

新开发历史是完整研究包里的 `continuation_runs/NEXT_DEVELOPMENT_HISTORY.json`，共58条可回放来源记录（同一历史数据集，不是58个独立世界）。它没有确认结果。

使用 `evaluation/windowed_replay.py` 的 `build_windows` 和 `replay_pool`，不要恢复全局预算把晚期记录饿死的旧逻辑。各窗口仅能接收窗口开始前已完成的上下文；最新批窗口单独标明 `replay_window`。

提案由当前模型读取新开发历史后写成新的 JSON，随后用 `engine_calibration.generate_population` 生成4096有效配方变体。它不是自动调用4096次外部大模型，也不支持任意代码自我改写。

新的执行目录必须独立命名；参考 `continuation_runs/run_windowed_cycle.py`，不要直接改写已冻结的 PROTOCOL.json。定量结果仍对比同一折V20Y，若改基线为更高分版本，必须先构造其同折参考并版本化。

当前最重要的未解决问题是泛化，不是执行器卡住：小幅开发收益在确认可反转。下一步应具体研究教师预测的训练样本量差异、可学残差的跨折稳定性或经过控制的神经正则化，而不是仅把神经网络训更久。

## GitHub 归档边界

本目录保存可读报告、机器检查点、干净验证、恢复说明和可重建源码补丁。完整42MB研究证据包包含真实训练标签、历史数据、预测、教师/校准模型和日志，仅供队内；精确归档身份见 `UPLOAD_MANIFEST.json`。

加载已存组件教师应使用 `evaluation.trusted_component_loader.load_component_teacher(path, expected_sha256)`，它先校验文件，再注册历史动态类。只加载可信模型；校验哈希不使不可信pickle安全。

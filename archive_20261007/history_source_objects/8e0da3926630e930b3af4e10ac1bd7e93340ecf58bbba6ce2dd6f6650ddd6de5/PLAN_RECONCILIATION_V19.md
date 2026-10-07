# 方案与当前研究状态对齐（2026-10-05）

`C:\Users\huani\Downloads\方案.md` 给出的边界与当前审计结论一致：Dream-RSI 只能放在实验搜索层，最终模型仍是离线监督回归器；GRPO 只有在真实组内反馈会改变下一批动作时才成立。

## 已确认

- `data_audit.json` 的 V2 数据边界通过：2754 条训练、322 条测试、22 个输入列（21 数值 + `spout_no`），无 NaN/Inf、无 train/test 键重叠、无完全重复特征行。
- `pilot_results.json` 只是探索性开发 OOF；HistGB L2 的 95.1977 不能当官方分数，也不能当隐藏测试结论。
- 先前 V18/残差批次的单次运行结果不能作为 Dream-RSI 证据。审计发现固定候选表、父子 WMAPE 分母不一致、`pa` 是 full-a in-sample 预测、admission/source hash 不一致。
- 本地 `cpu_residual_diagnosis_v2` 已真实使用 10×2=20 线程完成；三个外层世界没有全双目标正增益，因此没有 ZIP。

## 当前阻塞

要把选择层的内层分数用于严格搜索，需要每个 dev×inner-fold 的 parent-only warm 专家和独立 manifest。现有 warm manifest 覆盖 1376/1377 条全量 fit，而目标 fold 只有 733/734 条；审计脚本已 fail-closed，没有把全量权重伪装成 fold OOF。

## 下一条可运行主线

先完成真实 fold-only parent 重训与 `parent_oof_rebuild_v1` 验收，再启动 `dream_rsi_feedback_v19`：控制器只读取已完成的全部观测，用真实组内优势更新动作分布；下一段 proposal 必须携带 `parent_action_id`、历史 hash 和 controller-state hash，并且真实测量前不赋分。WMAPE 统一使用 `sum(abs(y_true))` 分母，保存 model/optimizer/Python/NumPy/Torch/CUDA RNG，并做 fresh-process restore/hash 检查。

在该门通过前，云端 GPU 不启动旧协议；避免把短时 GPU 脉冲误报为有效研究吞吐。新批次通过静态审计后再一次性上传持久 worker，实时记录 GPU 利用率和实际候选数量。

`方案.md` 中的 GRPO、预测编码和完整 Dream-RSI 均保持“可选研究模块”标记，不能把固定菜单或单棵树上的选择器称为已完成方法。

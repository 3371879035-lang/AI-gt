# 高炉版本管理索引（2026-09-28）

## 当前建议

- 已知官方最好：ProductAugmented_322，96.5067。
- 提交包目录：[releases/submission_candidates_20260928](releases/submission_candidates_20260928)。
- V8 没有生成新的合法 submission.zip；R25b/R26/R27 只有开发折预测，不能直接伪装成提交文件。
- V8 完整研究归档：[archive/codex-massdream-v2/20260928_v8](archive/codex-massdream-v2/20260928_v8)。

## 下午与晚上的研究结论

2026-09-27 下午至晚上的研究包已经归档在 `archive/research_packages_20260927`，R25b/R26/R27/V8 归档在 `archive/codex-massdream-v2/20260928_v8`。其中：

- R04 的 `AugmentedSparseJoint_322` 是下午实际导出的提交包，之后已得到官方成绩 **96.5002**，低于 ProductAugmented 的 96.5067。
- R05–R11 以及后续 R12–R27/V8 都是开发集、历史确认集或结构审计；记录明确写明 `new_submission_exported=false`，没有新的合法 322 行提交包，也没有新的官方成绩。
- 因此，下午和晚上的研究不能再提供一个“尚未用过的新 ZIP”。研究包里的开发预测不能直接上传比赛。
- 下午与晚间研究包：[archive/research_packages_20260927](archive/research_packages_20260927)。

## 下午与晚间结果

- 午后结构探索 R05：保留 `AugmentedSparseJoint_322`，同历史确认集本地分 `96.519128`；没有生成新的 submission ZIP。该包后来已有官方回执 `96.5002`。
- 反馈闭环研究：匹配本地确认分 `96.503394`，没有生成新的 submission ZIP。
- 联合平滑函数研究：最佳新本地分约 `96.292032`，低于参考，停止导出。
- 夜间 `additive_calibrated_3fold`：本地确认分 `96.496604`，没有官方回执，低于当前已知官方最好，不作为首选。

## 为什么之前不在 D 盘

最新研究运行在独立 worktree：C:\Users\huani\.codex\worktrees\duration-ordinal\AI+钢铁，分支 codex/massdream-v2，Commit 33b22b95d0b790ad8ba1c8948809cadc032d69d8。
D:\AI+钢铁 是旧 main worktree，且有大量历史未跟踪文件。为避免覆盖旧实验，本次采用独立归档复制。

## 提交包状态

| 文件 | 已知状态 | 备注 |
|---|---:|---|
| 求放过_ProductAugmented_322_submission.zip | 96.5067 | 当前官方最佳 |
| 求放过_AugmentedSparseJoint_322_submission.zip | 96.5002 | 已有官方回执，未晋级 |
| 求放过_Night_sparse_half_322_submission.zip | 96.5011 | 历史官方成绩 |
| 求放过_Night_sparse_calibrated_5fold_322_submission.zip | 96.4982 | 历史官方成绩 |
| 求放过_Night_additive_calibrated_3fold_322_submission.zip | 未列为当前最佳 | 历史候选，线上结果需以实际回执为准 |
| V20X_Aggressive_Dual_2p5x.zip | 96.4731 | 已有官方回执，未晋级 |
| V20Y_Iron2p5_V18E_Time.zip | 96.4786 | 已有官方回执 |

所有 ZIP 内部均应只有 `result.csv`，但正式上传前仍建议按官网入口再次检查文件名和队名。

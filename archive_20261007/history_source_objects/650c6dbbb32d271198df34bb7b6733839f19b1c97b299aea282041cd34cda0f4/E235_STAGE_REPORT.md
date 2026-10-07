# E235 强父组合阶段报告

生成时间 UTC: 2026-10-03T22:52:13.253744+00:00

本阶段只读使用 AI+钢铁2 的 E235/W07 源与三折冻结模型；新输出写入 AI+钢铁3。所有分数是本地严格留出，不是官方分。

## 结果

| 固定结构 | dev0 | dev1 | dev2 | 均值 | 决定 |
|---|---:|---:|---:|---:|---|
| LOCAL_PROBE.json | -0.022519106 | -0.031504106 | -0.009272545 | -0.021098585 | 停止 |
| ORTHO_PROBE.json | -0.028341665 | -0.033914449 | -0.023172454 | -0.028476189 | 停止 |
| LINEAR_PROBE.json | -0.010508360 | -0.008189990 | -0.014586353 | -0.011094901 | 停止 |
| PARENT_BLEND_PROBE.json | -0.000434117 | 0.000111908 | -0.004255794 | -0.001526001 | 停止 |

## 解释

- 13 专家分歧残差在 FIT 上改善，但 held 三折全部变差；正交到父 Time 和既有 coupling 后仍全部变差。
- 固定 22 个输入线性残差三折全部变差，说明增加通用容量不是当前瓶颈。
- E235/W07 单一凸组合一折微正、两折负，均值负，不能作为全量候选。
- 因此没有全量重训、没有提交 ZIP、没有官方分数。E235 96.5136 仍是已核实父版本。

## GPU复核

RTX 4090 已在 `/home/ubuntu/ai_gt_gpu_20261003/e235_orthogonal_probe_20261004` 重放正交残差；CUDA 可用，三折排序与本地一致，GPU 与保存 CPU 解码最大差异 1.28e-5。

## 当前调度

当前无本任务 worker/queue，GPU 空闲。研究 actor 已基于真实三折反馈停止本阶段，下一阶段必须改变监督方程或表示，不继续扫 lambda、seed、epoch、宽度或 blend 系数。

## 源文件哈希

- `run_local_probe.py` SHA256 `c9a903197a1af4884b20ed61c9e6eac8b5c3ffc0a74c0b81fb3f198197c3c05c`
- `LOCAL_PROBE.json` SHA256 `048e63dc36a7615b98ebe6ece7170e484516aee63ce057777e56f1e15e54524c`
- `run_orthogonal_probe.py` SHA256 `ce47846589352837445eee1cddf0e9e969a37bd346185836b1a3b2bf5b727f14`
- `ORTHO_PROBE.json` SHA256 `2c323b61573c71abad274bf5eaf7a6d3c0262fa4267c13dfb8bc82ab7f3ba2ff`
- `run_linear_residual_probe.py` SHA256 `5b10a20d374895af78223661556be9a281223546fabeea8668b2fdfdd4715475`
- `LINEAR_PROBE.json` SHA256 `a6fbc97b0c42310f790c3449f51c0ae2336a6d6acdec56a1972ddc577dddf2d0`
- `run_parent_blend_probe.py` SHA256 `b4d1ab1354d87ad3968c395d8cfc4794bd0474e0b907f38f23aa0e9b433c3cd2`
- `PARENT_BLEND_PROBE.json` SHA256 `b99fa626da8b0d0a9eee02db513777dc3d700cd52f3763f8e538019420cd1e59`

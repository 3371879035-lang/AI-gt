# 昨晚 23:00 后最强本地信号复核

只读扫描 `strict_program_dream_v12-v17`、`gpu_feature_program_v9-v11`、`ctes_dpsr_v1` 以及 `dream_structure_v25` 的 v26/v27 结果。没有启动训练，没有读取或输出逐行标签。

## 前三名

### 1. v26 Transformer/MoE 四路群体（最强的“局部双目标”信号）

证据：[TRANSFORMER_SCORE.json](D:/AI+钢铁4/research/overnight_cpu_20261005/dream_structure_v25/TRANSFORMER_SCORE.json)。三个 outer world 各自都有一个双目标正变体，但变体编号不一致：

| world | 变体 | iron gain | time gain | 双正 |
|---|---:|---:|---:|---|
| 0 | 0 | +2.950209e-06 | +1.582093e-06 | 是 |
| 1 | 0 | +5.405107e-07 | +4.479888e-06 | 是 |
| 2 | 1 | +9.179324e-07 | +7.086311e-06 | 是 |

这说明 Transformer/MoE 方向有一个很小但一致的局部信号；但四路群体没有冻结前确定的单一选择，`TRANSFORMER_SCORE.json` 是把外层结果逐路评分后才知道哪个变体为正，不能直接称提交候选，也没有形成合规 ZIP。`transformer_blind_v26.py` 的 manifest 只证明 blind prediction，不证明最终选择门。

### 2. strict_program_dream v13，local_dev2

证据：[local_dev2 RESULT.json](D:/AI+钢铁4/research/overnight_cpu_20261005/strict_program_dream_v13/runs/local_dev2/RESULT.json)。选中的程序在三个 inner held-out folds 的双目标增益为：

```text
fold0: [+5.430262e-06, -1.179116e-04]
fold1: [+4.452161e-05, +2.325706e-04]
fold2: [+1.251902e-05, -5.258184e-06]
```

平均双目标增益约 `+2.864528e-05`，但只有 1/3 inner fold 双正，最差目标仍为 `-1.179116e-04`；结果状态为 `RESEARCH_ONLY_NO_OUTER_SCORE`，所以不是候选。

### 3. gpu_feature_program v9

证据：[v9 RESULT.json](D:/AI+钢铁4/research/overnight_cpu_20261005/gpu_feature_program_v9_runs/run_20261005_140603/RESULT.json)。模型确实从表达式 grammar 生成了新程序，但三折 outer 增益为：

```text
dev0: [-3.059605e-05, -1.723689e-04]
dev1: [-3.462821e-05, +1.694256e-05]
dev2: [+7.106849e-05, -8.710265e-06]
```

它展示了模型生成特征程序的真实机制，但没有任何 outer fold 双正。并且 v9-v11 绑定了云端完整 `dataset.npz`，outer `y` 物理上传，已被本目录的 `FINAL_AUDIT.md` 判为严格 INVALID；不能作为候选。

## 其他重点线

- `ctes_dpsr_v1`：最佳 architecture diagnostic 仍有一项目标为负（dev0 arch7 `[+9.107504e-06,-1.013261e-04]`；dev1 arch7 `[-1.468420e-04,-1.523464e-04]`；dev2 arch6 `[+1.522657e-05,-1.444348e-04]`），且只是 research-only diagnostic，没有双正候选。
- v27 `V27_SCORE.json` 三个 world 均 `dual_positive:false`：`[-6.066e-08,+1.764e-07]`、`[-9.019e-06,-2.382e-05]`、`[-8.027e-06,-2.750e-07]`，没有候选。

## 最终判定

这批结果中**没有可称为提交候选的包**。最值得继续的方法信号是 v26 的 Transformer/MoE 局部双目标变体，但必须在冻结前以 inner-only 规则确定每个 outer fold 的结构，再生成 query predictions；不能用已经看过的 outer 分数挑变体。v13 的程序搜索和 v9 的生成式特征程序是研究信号，不是可提交结果。

# Operator / NAS deadline evidence audit (2026-10-04 09:00 BJT review)

审计是只读完成的；没有训练、进程枚举，也没有修改 `D:\AI+钢铁` 旧目录。输出目录为 `D:\AI+钢铁3\research\cross_project_diagnosis_20261004\deadline_0900`。

## 结论

当前没有合格部署候选。此前摘要漏掉了一段有真实结果的 operator 证据：严格三折 OOF 的 `learned_L500` 在每一折都优于两个固定控制，但该结果不能作为独立架构迁移证据，因为图结构是在原始 1468-row FIT 上先选出的，而严格 OOF 的每个 held fold 与该 FIT 相交 479/500/489 个 ID。应把它标成“固定已选图的 OOF 控制比较/Time 机制诊断”，不能标成 nested NAS OOF 或独立 transfer gain。

父模型锚定残差有相反结论：canonical V16 parent 的三折均值 96.3457474853；Time-only learned residual 96.3449757894（delta -0.0007716959），允许 Iron+Time 的 residual 96.3450393677（delta -0.0007095337），均低于 parent，且按折符号混合。因此不应继续做 step/lr/系数搜索。

## 具体证据

### 1. 严格 OOF：真实正的 same-FIT paired 结果，但选择污染了独立性

- 冻结/反思：[OOF_STRICT_FREEZE_v1.json](D:\AI+钢铁\research\cross_project_diagnosis_20261004\new_method_v1\operator_learning\OOF_STRICT_FREEZE_v1.json)，sha256 `30088697c682f70e205b5b62b80fe1a999520510956f77c192529995ac528cbc`。
- 完整结果：[remote_oof_strict_v1/strict_v1/OOF_COMPLETED.json](D:\AI+钢铁\research\cross_project_diagnosis_20261004\new_method_v1\operator_learning\remote_oof_strict_v1\strict_v1\OOF_COMPLETED.json)，sha256 `15c35378a2e38cb0219f754f2e322a8543c8f6d0be3236ac0472f556ce58e30b`。
- 独立恢复/指标审计：[AUDIT_COMPLETED.json](D:\AI+钢铁\research\cross_project_diagnosis_20261004\new_method_v1\operator_learning\remote_oof_strict_v1\strict_v1\AUDIT_COMPLETED.json)，sha256 `1fec5662f27070a791d2106bd21e215e35d1c5873f6ac6342fbca2b85ef8f8a5`，`pass=true`，9/9 arm-fold 恢复和指标精确。
- 三折 aggregate held local score：`learned_L500=93.1970738855`，`fixed_product_Lpairs=92.9586695385`，`fixed_spline_residual_Lpairs=92.9793994814`。learned 每折 `93.3147442353/93.1648517576/93.1116256636` 都赢两个固定 arm；Iron WMAPE 与 fixed product 完全相同，优势集中在 Time。
- 独立性限制是实测的 ID 交集，不是推测：`architecture_learning/packets/FIT.pt`（FIT ID hash `6c4df170fe4d682f6ad2ff8fec9353b4a63738ceb37040fdd49ea6b187b4b912`，1468 IDs）与 strict OOF held IDs 的交集为 fold0 `479`、fold1 `500`、fold2 `489`；每折 train 也含原 FIT ID `989/968/979`。因此严格过程确实避免了 held label 在该次 retrain 进程中被读取，但不能避免 NAS 图选择曾使用这些 held rows 的标签。
- 结果可保留为：固定 genotype 的同预算 OOF 对照和 Time-only 机制诊断；不能作为独立架构 transfer 或部署授权。

### 2. Parent-anchored residual：负结果已闭环，且不值得继续调参

- Parent OOF：[PARENT_OOF_COMPLETED.json](D:\AI+钢铁\research\cross_project_diagnosis_20261004\new_method_v1\operator_learning\parent_anchored_operator_v1\parent_oof_run\PARENT_OOF_COMPLETED.json)，sha256 `57d5389c4d94ef4edfc80560dc28ff91cd264a743667e7a37cb52a17776aa1b7`；aggregate parent `96.3457474853`。
- Time-only evaluation：[remote_run2/EVAL_COMPLETED.json](D:\AI+钢铁\research\cross_project_diagnosis_20261004\new_method_v1\operator_learning\parent_anchored_operator_v1\remote_run2\EVAL_COMPLETED.json)，sha256 `3875959346f62f751668d80c4ab80f174805287240a3f2763eaece527ae3f1f4`；learned residual `96.3449757894`，平均 delta `-0.0007716959`，fold delta `[-0.0021743774,+0.0073471064,-0.0074910650]`。
- Both-target evaluation：[remote_run_both/EVAL_COMPLETED.json](D:\AI+钢铁\research\cross_project_diagnosis_20261004\new_method_v1\operator_learning\parent_anchored_operator_v1\remote_run_both\EVAL_COMPLETED.json)，sha256 `8558bcbdc56e962f354284fe2649bb48a987cc2440723bdcb09aa6b55a4709d0`；residual `96.3450393677`，delta `-0.0007095337`，fold delta `[-0.0028533936,+0.0083618164,-0.0076370239]`。
- 两份反思均已停止该家族：[REFLECTION_PARENT_ANCHORED_V1.json](D:\AI+钢铁\research\cross_project_diagnosis_20261004\new_method_v1\operator_learning\parent_anchored_operator_v1\REFLECTION_PARENT_ANCHORED_V1.json) sha `00f9c0c0c95180df70f0c8e5227c8284e526b0eab0507512c61dd6e08e89ba92`；[REFLECTION_PARENT_ANCHORED_BOTH_V1.json](D:\AI+钢铁\research\cross_project_diagnosis_20261004\new_method_v1\operator_learning\parent_anchored_operator_v1\REFLECTION_PARENT_ANCHORED_BOTH_V1.json) sha `240ac9daede17d3dd0e88801adb4c8fd14b7c087e3c5ccdd82cc4f9ff921a447`。

### 3. Parent branch 的 artifact closure gap

本地 parent branch 只有 `EVAL_COMPLETED.json`、driver、OOF prediction/train packets 和 `upload_bundle.zip`（zip SHA256 `3b1e66ff066e50da871798ad97de89bf35451e1ed77ec9ffeb910c17bb104548`，仅 10 entries：脚本与每折 train/held NPZ）；`remote_run2`/`remote_run_both` 的 12 个 per-fold `checkpoint.pt`、训练曲线、optimizer/RNG/sampler 状态没有出现在本地。`residual_phase.py` 只保存 model `state`、mean/scale、genotype 和 step；没有 Adam、RNG 或 sampler 真状态。因此该 branch 的数值结论可审计，不能宣称 exact resume/retrain archive。若远端仍可读，截止前唯一有价值的收尾是取回这些源/状态/日志并逐文件 hash；不应再开科学训练。

此外，`residual_phase.py` 的 Time-only eval 将 `parent_train_metrics` 与 `residual_train_metrics` 都写成 corrected `ptr` 的 metric，FIT train residual 字段语义错误；held parent/residual 计算使用了正确的 `hp/ph`，所以负的 held 结论不依赖该 mislabeled train 字段。报告中不要引用该 train 字段作科学证据。

## NAS closure

架构硬重训与 decoder 审计已有完整聚合材料：[COMPLETE_hard_L_PT.json](D:\AI+钢铁\research\cross_project_diagnosis_20261004\new_method_v1\architecture_learning\COMPLETE_hard_L_PT.json) sha `9d3290e87d41ce5dec7f9d9fa26e22098586f8ed0e4e4aa2a9df21f587c47a2b`；前置 metric gate：[PRE_METRIC_GATE.json](D:\AI+钢铁\research\cross_project_diagnosis_20261004\new_method_v1\architecture_learning\PRE_METRIC_GATE.json) sha `af1accf2cfbcbe3f493e7157d16a8469ce9e1b4c2888d9f7ecbe787a04969f28`，声明 79 artifacts、12 evaluations、source/checkpoint/prediction hashes verified，且边界是 saved-decoder verification，不是完整训练轨迹重建。最新 actor 结论是 stop current NAS/residual deployment；HGB parent-anchored residual OOF 也在三折均输 parent（[HGB_OOF_RESULTS.json](D:\AI+钢铁\research\cross_project_diagnosis_20261004\new_method_v1\architecture_learning\anchored_residual_v1\HGB_OOF_RESULTS.json)，sha `bb3ebeaf78689fd0e1be718be851ac75c395c661783bcd352bd84339b71becc`）。没有可转成 ZIP 的 NAS candidate。

## 截止前建议

1. 把 strict OOF 的 positive result 以“固定已选图、非 nested 独立迁移”写入总报告，并保留上述交集计数。
2. 只做 artifact retrieval/manifest/hash：优先 parent branch 的远端 checkpoint、源、driver、曲线；若远端不可读，明确记录 exact-resume 不成立。
3. 不启动 operator/NAS 新训练、不做 step/lr/seed sweep、不读 query truth，不制作官方 ZIP。

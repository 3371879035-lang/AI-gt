# 求放过_T2_6seed_ProductTime_322 —— 复现代码包

**官方成绩**：split=synthetic_round2_v2, samples=322, wmape_iron=0.035057, wmape_time=0.034711, **总得分 96.5116**

## 1. 方法与公式
- 铁水列 = 冠军 (ProductAugmented_322) 的铁水列，**逐位未改动**；
- 时长列 = `0.5 × MDV2_time + 0.5 × mean(6 个专家预测的时长列)`；
- 6 个专家的 seed：`260927 260928 260931 260932 260933 260934`；
  模型 = `code/distribution.py` + `code/recipe.json`（width16 / depth2 / median_mae / product_augmented 三对交互 / 300 epoch 预算内早停）。

## 2. 复现（推荐路径 A：零训练、逐位一致）
```
python verify.py          # 组装并核对
python predict.py out.csv # 只出结果
```
`result.csv` 为提交原件的字节副本，其 sha256 = `1716f4bad0db4424c33f5f97356b4a17241df95da66eaed946729a70f678837a`
`verify.py` 会重新组装并断言与 `result.csv` **逐字节相同**。

### 目录
```
result.csv                     提交原件（322 行）
predict.py                     组装脚本（只读下面的 npz，不训练）
verify.py                      一致性校验
MANIFEST.json                  全部文件 sha256 + 公式 + 成绩记录
experts/pred_<seed>.npz        6 个专家各自 322 行的预测（时长列参与平均）
baseline/mdv2_time.npz         MDV2 基线时长（由 2×冠军时长 − 前两个专家均值反解，已验证 max|Δ|=0）
champion/ProductAugmented_322_result.csv   铁水列来源（96.5067 那一版）
code/distribution.py           冻结模型代码
code/recipe.json               冻结超参
code/train_one_seed.py         路径 B：单专家重训脚本（诊断用）
requirements.txt               环境
```

## 3. 路径 B 的注意（必须读）
论文级别地重训**不符合**逐位复现：同代码同 seed 换一台机器，时长预测实测漂移
**mean |Δ| ≈ 0.234 秒、max ≈ 1.505 秒**（GitHub runner 对照实验），远大于本方案带来的增益。
因此**结果复现以路径 A 为准**（冻结预测 → 组装），路径 B 仅供评审观察训练过程。

## 4. 环境
Python 3.14.3 / numpy 2.4.2 / pandas 3.0.2 / torch 2.11.0+cpu（见 requirements.txt）。
离线可运行；无任何外部预训练权重；单次组装耗时 < 1 秒。

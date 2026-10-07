# 求放过_T2_6seed_ProductTime_322 — 复赛代码与模型提交包

**线上成绩（官方回执）**：`split=synthetic_round2_v2, samples=322, wmape_iron=0.035057, wmape_time=0.034711, 总得分 96.5116`
提交件 `result.csv` 的 sha256：`1716f4bad0db4424c33f5f97356b4a17241df95da66eaed946729a70f678837a`

## 1. 运行方式（离线、无需训练、< 1 秒）
```bash
pip install -r requirements.txt
python run.py                 # 生成 result.csv
python code/assemble.py /tmp/out.csv   # 指定输出路径
```
`run.py` 会打印输出的 sha256，应与上面的提交哈希完全一致。

## 2. 目录结构
```
run.py                      一键复现入口
requirements.txt            依赖（亦可只用 numpy：见 §5）
code/assemble.py            组装与写出 result.csv（权威复现路径）
code/data_io.py             官方数据读取与特征名（core.py，供训练路径使用）
code/distribution.py        冻结的专家模型代码（结构说明）
code/recipe.json            冻结超参
code/train_experts.py       可选训练脚本（随机过程，见 §4）
model/experts/pred_*.npz    6 个专家在测试集上的输出（提交所用）
model/mdv2_time.npz         MDV2 时长基线
model/champion_iron.csv     冠军铁水列来源（本队 96.5067 提交件，逐位未改）
docs/METHOD.md              方法、公式与来源链
docs/REPRODUCIBILITY.md     可复现性说明与实测漂移
docs/CHECKLIST.md           赛题要求 ↔ 本包文件的对照
evidence/submitted_result.csv  提交原件（字节副本）
```

## 3. 方法
- 铁水列：本队冠军提交（ProductAugmented_322，官方 96.5067）的铁水列，未做任何改动；
- 时长列：`0.5 × MDV2_time + 0.5 × mean(6 个专家的时长预测)`；
- 专家：seed `260927 260928 260931 260932 260933 260934`，结构 = `code/distribution.py`，
  超参 = `code/recipe.json`（width16 / depth2 / median_mae / additive backbone / 三对 product_augmented 交互 / 300 epoch 预算内早停）；
- 数据：赛题官方 `train_*/test_*` CSV，无任何外部数据、无外部预训练权重。

## 4. 可复现性（重要）
- **权威路径**：`model/experts/pred_*.npz` 是提交时所用的 6 个专家输出（冻结数组）。
  `code/assemble.py` 只做加载与加权平均，**纯 numpy，逐位可复现**，在任何机器/环境下输出同一个 `result.csv`。
- **训练路径**：`code/train_experts.py` 提供完整训练代码与随机种子。训练是随机过程：
  换机器重训实测时长预测漂移 **mean |Δ| ≈ 0.234 s、max ≈ 1.505 s**；即使同机重跑，早停轮数也会变化。
  因此**结果复现以权威路径为准**，训练路径用于说明模型结构与训练过程。
- 本包不依赖网络、不依赖 GPU、不需要比赛标签。

## 5. 环境
Python 3.14.3 / numpy 2.4.2（组装仅需 numpy，其余依赖供训练路径使用）。
单次组装耗时 < 1 秒；全量 322 行推理远低于赛题 1 秒/样本、30 分钟的限制。

## 6. 输入输出目录结构
```
T2_code_submission/
  run.py                  一键复现入口（输出 ./result.csv）
  requirements.txt        依赖（组装仅需 numpy；其余为训练路径可选依赖）
  environment.yml         等价 conda 环境定义
  code/
    assemble.py           模型加载 + 预测推理 + 写出 result.csv（权威复现路径）
    data_io.py            官方数据读取与特征名定义（训练路径使用）
    distribution.py       冻结的专家模型结构
    recipe.json           冻结超参
    train_experts.py      可选训练脚本（随机过程，见第 4 节）
  model/
    experts/pred_*.npz    6 个专家的测试集输出（提交所用，输入）
    mdv2_time.npz         MDV2 时长基线（输入）
    champion_iron.csv     铁水列来源（本队 96.5067 提交件，输入）
  docs/
    技术报告.docx          技术报告（Word，约 3700 字，满足不少于 3000 字）
    METHOD.md             方法、公式与来源链
    REPRODUCIBILITY.md    可复现性说明与实测漂移
    CHECKLIST.md          赛题要求与本包文件对照
  evidence/               提交原件、官方回执、铁水链上游提交件
  MANIFEST.json           全部文件 sha256
  SHA256SUMS.txt
```
**输入**：model 目录下的冻结模型产物；训练路径另需赛道官方数据。
**输出**：运行目录下的 result.csv（sample_id,pred_tap_iron,pred_tap_time_len，322 行），与提交件逐字节一致。

## 7. 结果包命名提醒
赛题规定复赛结果压缩包命名为 teamname_bf_tap_predict_round2.zip（teamname 为队名），本队对应
求放过_bf_tap_predict_round2.zip，压缩包内仅含一个 result.csv。
本目录 evidence/submitted_result.csv 即该结果文件，可直接打包使用。

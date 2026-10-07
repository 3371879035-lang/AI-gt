# 求放过 —— 复赛作品说明（代码与数据）

**线上成绩**：`split=synthetic_round2_v2, samples=322, wmape_iron=0.035057, wmape_time=0.034711, 总得分 96.5116`

## 1. 一键复现（离线、无需训练、< 1 秒）
```bash
pip install numpy            # 组装路径仅需 numpy；训练路径见 requirements.txt
python run.py                # 在当前目录生成 result.csv
python code/assemble.py out.csv   # 也可指定输出路径
```
脚本会打印输出文件的 sha256，应等于提交件的
`1716f4bad0db4424c33f5f97356b4a17241df95da66eaed946729a70f678837a`。

## 2. 作品目录结构（按官方附件2规定）
```
参赛团队编号-求放过-复赛-队长姓名/
  参赛团队编号-技术方案.PDF        技术报告（PDF，约 3700 字）
  参赛团队编号-模型文件/            模型产物（专家输出、时长基线、铁水列来源）
  参赛团队编号-代码与数据/        本目录
    run.py                   一键复现入口
    code/assemble.py         模型加载 + 预测推理 + 写出 result.csv（权威路径）
    code/data_io.py          官方数据读取与特征名定义
    code/distribution.py     冻结的专家模型结构
    code/recipe.json         冻结超参
    code/train_experts.py    可选训练脚本（随机过程，见 §4）
    docs/                    技术报告源文件、方法、可复现性说明、对照表
    evidence/                提交原件与官方回执、铁水链上游提交件
    requirements.txt         依赖
    environment.yml          等价 conda 环境
    README-数据说明.md      数据使用说明
```
**输入**：同级「模型文件」目录下的冻结产物；训练路径另需官方数据集。
**输出**：运行目录下的 `result.csv`（`sample_id,pred_tap_iron,pred_tap_time_len`，322 行）。

## 3. 方法
- 铁水列：本队冠军提交（ProductAugmented_322，官方 96.5067）的铁水列，逐位未改；
- 时长列：`0.5 × MDV2_time + 0.5 × mean(6 个专家的时长预测)`；
- 专家种子：260927 260928 260931 260932 260933 260934，结构 = `code/distribution.py`，超参 = `code/recipe.json`。

## 4. 可复现性（重要）
- **权威路径**：`run.py` / `code/assemble.py` 只做加载与加权平均，**纯 numpy、逐位可复现**，任意机器/环境输出同一个 `result.csv`。
- **训练路径**：`code/train_experts.py` 提供完整训练代码与随机种子。神经网络训练是随机过程：换机器重训实测时长预测漂移 **mean 0.234 分钟 / max 1.505 分钟**；同机重跑早停轮数亦会变化。
  因此**结果复现以权威路径为准**，训练脚本用于说明模型结构与训练过程。
- 本作品不依赖网络、不依赖 GPU、不使用比赛标签。

## 5. 环境
Python 3.10+ / numpy 2.4.2（组装仅需 numpy）；训练路径另需 pandas/scipy/torch（见 requirements.txt 与 environment.yml）。

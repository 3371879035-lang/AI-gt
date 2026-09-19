# AIC 高炉铁次预测：初赛 CPU 方案

## 先提交什么

`output/teamname_bf_tap_predict_prelim.zip` 是初赛结果包。把文件名的 `teamname` 改为实际队名，其余后缀不变。ZIP 根目录只含一个 `result.csv`，不要把源码、报告或模型放入结果 ZIP。

**本项目已经完成训练和本地验证；尚未替你登录官网上传，官方初赛得分未知。**

预测覆盖实际 `test_a_samples.csv` 的 335 个样本。工程包不含赛事原始数据，请保留你自己的原始数据包。

## 结果和限制

最终模型：两个从头训练的 CatBoost 回归器，预测平均出铁速率和时长，二者相乘得到出铁量。使用 129 个因果特征；开发阶段共构造并比较了 504 个特征。全程 CPU，无模型 API、无外部数据、无预训练权重。

本地分数：9 月 85.2192、10 月 83.0633、11 月 85.1287。9/10 月用于模型选择；11 月未参与选择，是留出检验。11 月简单统计基线已达 85.1051，最终方法提升只有 0.0236 分，不能据此宣称显著优势或保证获奖。

具体方案、全部对比、数据问题和风险见 `reports/技术与验证报告.md`。

## 环境

实际测试环境为 Linux / Python 3.13.5 / CPU；依赖版本见 requirements.txt。依赖建议在 Python 3.11 或更新的独立虚拟环境中安装。本次只在上述 Linux 环境运行验证，未实测你的 Windows 电脑。

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

本地复现不是上传前的必要步骤：交付的 ZIP 已经包含预测结果。

## 数据目录

解压官方压缩包，找到实际含有 `train/` 和 `test/` 的目录，例如：

```text
input/
  train/
    train_samples.csv
    operation_hourly.csv
    burden_change.csv
    tap_history_train.csv
    data_dictionary.xlsx
  test/
    test_a_samples.csv
    test_b_samples.csv
    test_c_samples.csv
    result_template.csv
    ...
```

`--data` 传入上面的 `input`，不是 `train`，也不是 ZIP 文件。路径有空格或中文时加引号。程序只用 test_a；不会把 B/C 样本混入初赛。

## 从保存模型复现结果（不重新训练）

在本工程目录执行：

```bash
python pipeline.py predict --data "你的数据目录" --model-dir output/models --out reproduced --team-name "你的队名"
```

生成 `reproduced/result.csv`、结果 ZIP 和 `submission_checks.json`。保存模型重新加载后，结果 CSV 与交付版本的 SHA-256 已验证完全相同。

## 从头重新训练

```bash
python pipeline.py train --data "你的数据目录" --out retrained --team-name "你的队名"
```

固定配置为 `selection.json`。训练、特征处理和推理均离线，不需要 GPU。不设置服务器长期后台任务，不自动上传任何数据。

## 重做验证和单元测试

以下步骤不是初赛上传必需；完整候选对比额外需要 CPU PyTorch。

```bash
python -m pip install -r requirements-experiments.txt
python reproduce_validation.py --data "你的数据目录" --out validation_reproduction
python -m pytest -q
```

开启实际数据的未来信息扰动测试：

```bash
# Linux / macOS
AIC_DATA_DIR="你的数据目录" python -m pytest -q
# Windows PowerShell
$env:AIC_DATA_DIR="你的数据目录"
python -m pytest -q
```

默认测试会跳过需要原始数据的集成检查；本次带原始数据运行，12 项测试全部通过。

数据审计：

```bash
python audit.py --data "你的数据目录" --out audit.json
```

## 目录和用途

- `core.py`：CSV、时间轴、评分、已知开铁节奏、结果输出。
- `features.py`：仅过去可见的炉况、变料和月初冻结历史。
- `models.py`：候选模型与最终“速率×时长”模型。
- `experiment.py`、`select_ensemble.py`：时间验证和开发集选择。
- `pipeline.py`：从头训练、原生模型加载、结果检查与打包。
- `reproduce_validation.py`：一条命令复现候选模型比较。
- `output/models/`：最终两个 CatBoost 模型及清单。
- `reports/`：审计、实验记录、指标和技术报告。

## 使用边界

数据只用于本赛事。不要把原始数据、含敏感内容的日志或训练产物公开到 GitHub。源码可在符合赛事及第三方依赖许可的前提下提交给赛事方。本文不宣称该模型可以直接用于真实高炉调度。

源规则：
https://www.aicomp.cn/tracks/tracks-6/4177.html
https://www.aicomp.cn/notice/notice-3/5248.html

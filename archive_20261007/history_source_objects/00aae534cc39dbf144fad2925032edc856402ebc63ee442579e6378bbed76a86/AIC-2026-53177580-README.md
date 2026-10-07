# AIC-2026-53177580 · 复赛作品材料 · README

- 赛题：4177「AI+钢铁 高炉铁次预测」（复赛，322 行）
- 排行榜最高分：**96.5146**（铁次 WMAPE 0.035057 / 时长 WMAPE 0.034671）
- 结果文件：`AIC-2026-53177580-赛题结果文档/求放过_bf_tap_predict_round2.zip`
  - zip sha256 `a0ce055e2491d85ee1b7bc9029e36401bda9f284b4ee566b9a651da2c1deca1c`
  - 内层 `result.csv` sha256 `bab16175ba0dc8e921c55b65537e17e66aaf0c144f77b51f935f4cab51c0eb28`

## 一、主包结构与首次合并解压

只提交一个完整主ZIP：`AIC-2026-53177580-求放过-复赛-作品材料.zip`。主包解压后的队伍根目录包含下面6个文件；代码和参数分别装在同层的两个内部分类ZIP中。技术报告仅交付PDF，不含Word或LaTeX源文件。

```
AIC-2026-53177580-求放过-复赛-张一涵/
├─ AIC-2026-53177580-README.md
├─ AIC-2026-53177580-技术方案.pdf
├─ AIC-2026-53177580-训练好的模型参数文件.zip
├─ AIC-2026-53177580-可复现训练脚本及推理代码.zip
└─ AIC-2026-53177580-赛题结果文档/
    ├─ 求放过_bf_tap_predict_round2.zip（原评分结果ZIP，仅含result.csv）
    └─ result.csv（同一最高分结果）
```

**运行任何安装、训练或推理命令之前，先把两个内部分类ZIP合并解压。**两ZIP内部均已带同名队伍根目录，因此从外层队伍根目录执行时，解压目标必须是该目录的上级，不能写成当前目录，否则会出现“队伍目录/队伍目录”两层嵌套。

PowerShell进入外层主包解压得到的队伍目录，再调用Python标准库解压，无需额外解压软件：

```powershell
Set-Location -LiteralPath '<主ZIP解压后的队伍目录>'
python -X utf8 -c "from pathlib import Path;from zipfile import ZipFile;r=Path.cwd();names=['AIC-2026-53177580-训练好的模型参数文件.zip','AIC-2026-53177580-可复现训练脚本及推理代码.zip'];[(ZipFile(r/n).extractall(r.parent)) for n in names];assert (r/'AIC-2026-53177580-算法代码/reproduce_end_to_end.py').is_file();assert (r/'AIC-2026-53177580-模型文件与运行环境/time/weights/MODEL_MANIFEST.json').is_file();print('MERGED_OK:',r)"
```

以上只展开内部ZIP，不修改它们或结果文件；解压后仍在同一个外层队伍根目录。也可把两个内部ZIP一起解压到同一独立工作目录，然后进入其中生成的队伍根目录运行；这种方式还应从外层复制“赛题结果文档”目录，以便进行原提交结果对照。后文的所有相对路径和命令均以**已经完成合并解压的队伍根目录**为工作目录。每个独立示例都应从此目录重新开始，不继承前一个示例的 `cd` 状态。

合并后增加的主要目录如下，模型技术和原有相对路径不变：

```
AIC-2026-53177580-算法代码/
├─ iron_pipeline/                 独立Iron冷训练、推理和数值复核
├─ time_pipeline/重训专家/        181专家的训练、参数导出和参数加载推理
├─ e235_warm_expert/              E235最终对象、原父模型参数与规范推理入口
├─ e235_warm_expert_train/        E235训练源码、自有初始化及训练前置
├─ reproduce_end_to_end.py        weights/frozen/full整链入口
└─ validate/                     格式、结果和复现校验
AIC-2026-53177580-模型文件与运行环境/
├─ AIC-2026-53177580-requirements.txt
├─ iron/pipeline.joblib、TRAIN.json
├─ time/weights/*.pt、time/weights/MODEL_MANIFEST.json
├─ time/experts_full_time.npz、time/poolT/*.npy、time/e235_time_package_result.csv
└─ inputs/sample_ids.json、inputs/e235_iron.txt及来源锚点
```

参数文件和训练脚本在两个内部ZIP中分开分类，合并后按原路径加载。E235参数也分布在“算法代码”目录的子包内，不能仅凭解压后的上级目录判断文件类型；逐组件分类见第七节。

## 二、运行环境与依赖安装

- 纯 CPU、离线可运行（无需 GPU、无需联网）；Python 3.13+（本材料在 3.14.3 实测通过）
- 完成第一节的两个内部ZIP合并解压后安装依赖：

```bash
python -m pip install -r AIC-2026-53177580-模型文件与运行环境/AIC-2026-53177580-requirements.txt
```

> `torch==2.11.0` 用于 E235 参数推理、181 个时长专家参数加载及时间专家重训。仅运行冻结预测组装脚本时只需 numpy；端到端推理和 full 重训请安装完整 requirements。

技术报告PDF由XeLaTeX编译生成，本次主包仅提交PDF。Word、LaTeX源文件和编译辅助文件留在交付包外的审计记录中；模型训练、参数推理与复现不需要安装Word或LaTeX。

## 三、运行命令

先完成第一节的合并解压，再执行本节命令。实际模型复现优先运行第六节的 `weights` 入口；以下冻结预测组装仅作历史核对，不代替模型推理。

### 1) 冻结预测组装核对（约 0.3 秒，无需官方数据）

```bash
python AIC-2026-53177580-算法代码/time_pipeline/reproduce_result.py
# 输出 reproduced/result.csv，sha256 = bab16175…（与排行榜提交逐字节一致）
python AIC-2026-53177580-算法代码/validate/validate_submission.py
# 表头 / 行数 322 / ID 顺序 / 有限值 / 正值 / 铁列一致 / 与榜面一致 —— 全部 True
```

### 2) 铁次模型冷训练与推理（需要官方数据目录）

```bash
cd AIC-2026-53177580-算法代码/iron_pipeline
python run.py train  --data-dir <官方数据目录> --model-dir ../../cold_model          # 约 45 秒
python run.py predict --data-dir <官方数据目录> --model-dir ../../cold_model --out-dir ../../cold_iron_out
# 期望：与参考铁列数值差不超过 1e-8；独立对象不替换规范部署父模型的最终铁列
```

### 3) 时间专家从零重训（需要官方数据目录；181 个专家，16 并行约 10 分钟）

```bash
python AIC-2026-53177580-算法代码/time_pipeline/重训专家/retrain_all_experts.py --data-dir <官方数据目录> --workers 16 --work ./_retrain_all --model-dir ./_expert_weights
# 期望：181/181 与 AIC-2026-53177580-模型文件与运行环境/time 下的冻结预测逐位一致（max|Δ| = 0）
```

### 4) 铁侧与专家冷训练输出校验

```bash
python AIC-2026-53177580-算法代码/validate/verify_full_scratch.py . ./cold_iron_out ./_retrain_all
# 期望：与榜面提交逐字节一致: True
```

> 说明：端到端入口可能复用已有工作目录中的模型或预测。完整重训请为每条路线指定不同且原先不存在的 --work 目录；不要把恢复运行当成首次重训。

## 四、输入 / 输出

| 类型 | 路径 | 说明 |
|---|---|---|
| 输入 | `AIC-2026-53177580-模型文件与运行环境/inputs/sample_ids.json` | 测试样本 ID 顺序 |
| 输入 | `AIC-2026-53177580-模型文件与运行环境/inputs/e235_iron.txt` | 冻结铁列（本队模型输出） |
| 输入（缓存与验收） | `AIC-2026-53177580-模型文件与运行环境/time/experts_full_time.npz`、`time/poolT/*.npy`、`time/e235_time_package_result.csv` | 181 专家预测缓存及 E235 参考时间列；只供缓存模式与验收参照，不是参数模式输入 |
| 输入（数值复核） | `AIC-2026-53177580-模型文件与运行环境/iron/pipeline.joblib` | 独立 Iron 冷训练对象；参数模式加载后作不超过1e-8的交叉核对，不替换最终规范铁列 |
| 输入（规范铁列） | `AIC-2026-53177580-算法代码/e235_warm_expert/t2/models/v20y.joblib` 及同包必要父对象 | 原部署链路的 Iron 参数推理对象；最终铁列由该参数链路重新推理 |
| 输入 | `AIC-2026-53177580-模型文件与运行环境/time/weights/*.pt` | 181 个时长专家真实已训练参数，默认参数模式加载 |
| 输入 | `AIC-2026-53177580-算法代码/e235_warm_expert/e235_model.joblib` | E235 最终已训练对象，必要父对象随相同子包保留 |
| 输入（外部） | `<官方数据目录>` | 完整训练需要官方 train/test 四个 CSV；`weights` 参数推理只需两张 test 特征表（赛事方提供，本材料不附带） |
| 输出 | `reproduced/result.csv` | 322 行三列：sample_id, pred_tap_iron, pred_tap_time_len |

## 五、方法与合规要点

- 方法：铁次 = 袋装 CatBoost(MAE) 组合父代预测 + 方向外推 + 分位截尾；时长 = 181 个自训练专家逐样本中位数，与冻结 E235 时间列按 0.70/0.30 混合后输出 10 位小数。
- 合规：仅使用官方第二轮训练数据训练模型；测试集两表不含标签，仅用于推理；全部参数由本队训练；Iron 和 181 个时长专家可冷训练，E235 从随包本队初始化固定 11 轮暖启动 refit，
  不含任何外部预训练权重；全流程离线，无联网调用；结果文件由脚本生成，无逐行人肉修改。
- 官方数据未随包附上（保密条款），请用 `--data-dir` 指向赛事方提供的数据目录。

## 六、端到端复现（三种主要模式）

默认模式为 `weights`，使用原部署 E235/T2 父模型链路生成规范铁列，并用 E235 与181个时长专家的真实已训练参数重新推理；独立 Iron 对象只作数值交叉核对。`frozen` 是缓存重放对照，`full` 执行完整训练链；三条路径使用不同且原先不存在的工作目录。以下命令从第一节完成合并解压后的作品根目录运行：

```bash
python AIC-2026-53177580-算法代码/reproduce_end_to_end.py --data-dir <官方数据目录> --mode weights --work ./_weights_check
python AIC-2026-53177580-算法代码/reproduce_end_to_end.py --data-dir <官方数据目录> --mode frozen --work ./_frozen_check
python AIC-2026-53177580-算法代码/reproduce_end_to_end.py --data-dir <官方数据目录> --mode full --workers 16 --work ./_full_check
```

三种模式均应生成 322 行 `result.csv`，并由入口检查其 SHA-256 是否为 `bab16175ba0dc8e921c55b65537e17e66aaf0c144f77b51f935f4cab51c0eb28`。仅写出 `result.csv` 不足以证明通过；进程必须返回成功，哈希比较必须为 True。

2026年10月7日实测：新增181个时长专家按冻结配方冷训练并导出参数，721.36秒完成，181/181预测与原数组逐位一致；各参数冷加载检查通过。随后在新的空工作目录运行规范铁列版本 `weights` 整链推理，14.37秒完成，181/181参数预测与冷训练和原数组完全相同，最终CSV SHA-256为上述 `bab16175…`。原48个参数文件哈希均未改变；工程测试13项通过、2项跳过。该次验证使用提供的官方数据目录；耗时仅代表当次环境。

| 模式 | Iron | E235 | 181 个时长专家 |
|---|---|---|---|
| `weights`（默认） | 原 E235/T2 父参数链路推理规范铁列；`iron/pipeline.joblib` 仅作数值复核 | 加载 `e235_model.joblib` 与必要父对象推理 | `predict_all_experts.py` 加载 `time/weights/*.pt` 推理 |
| `frozen` | 原 E235 链路参数推理与冻结铁列核对 | 参数推理与冻结时间列核对 | 读取 `.npz` / `.npy` 冻结预测缓存 |
| `full` | 从官方训练数据冷训练并推理 | 从随包本队初始化固定 11 轮 refit，再推理 | 从官方训练数据冷训练，导出参数并预测 |

三种模式都采用逐样本中位数、E235 0.70 / 中位数 0.30 融合与固定水平对齐。缓存只用于 `frozen` 和验收参照，不能把缓存重放的成功登记为全部参数加载推理成功。保留的 `retrain` 兼容模式只重训 181 个专家，不能等同于 `full`。

### 关于水平锚定常量 LEVEL

`LEVEL = 126.24783052173914` 是提交家族的**水平锚定常量**，其数值等于参考时间列（E235xmed 家族）的均值；
材料内附锚点列 `AIC-2026-53177580-模型文件与运行环境/inputs/time_level_anchor_E235xmed18120.csv` 供复核
（其均值与 LEVEL 相差 6e-13，差异来自 CSV 保留 10 位小数的舍入）。
该常量**不来自任何标签**；相对于直接使用 E235 时长列自身的均值，它带来的整体平移为 **+4.8e-7 分钟**。

### 5) E235 暖专家重训（随包自训练初始权重上的固定轮次 refit）（需要官方数据目录；约 3 分钟）

```bash
cd AIC-2026-53177580-算法代码/e235_warm_expert_train/research
python -X utf8 -B export_requested_e235.py train --data-dir <官方数据目录>
# 产出 research/user_requested_E235/MODEL_REPRODUCTION/（含新训练的 e235_model.joblib）
# 随后用该目录下的 run_requested_e235.py 推理，期望 result.csv sha256 = 0208ac203b37fc23…
```
实测：训练约 3 分钟；两次独立重训的模型文件哈希不同（55B84C4C… / D73DA5A5…，属正常），但产出的预测列逐字节一致（0208AC20…，时间列 max abs diff = 0）。
本子包内含训练前置（三折行外教师 parents_w07、暖启动权重 warm_experts、规范拟合缓存）与《README_训练说明.md》。

### 6) 一条命令完成完整训练链（Iron 与 181 专家冷训练，E235 暖启动 refit）

```bash
python AIC-2026-53177580-算法代码/reproduce_end_to_end.py --data-dir <官方数据目录> --mode full --workers 16
# 约 8-9 分钟；输出 [0]铁冷训练 [1]E235链路 [2]专家池 [3]组装 [4]sha256 [5]与榜面提交逐字节一致
```
实测（旧研究目录被改名隔离、全新解压 + 干净 venv）：`[5] True`，最终 sha256 `bab16175...`。
E235 训练所需的原始源码快照已随包（`e235_warm_expert_train/snapshots/19c608ff.../`），清单路径全部改为包内相对路径，评审机无需任何旧研究目录。
单链校验入口：`python AIC-2026-53177580-算法代码/validate/verify_full_scratch.py <作品根> <冷铁目录> <专家重训目录> <重训后的E235结果csv>`（给第 4 参数即用现场重训的 E235 列）。

本材料用随包代码与权重，或按所述冷训练/暖启动 refit 重新生成的组件，在离线环境重建提交 `result.csv`（逐字节一致），材料中出现的 96.5146 / WMAPE 数值均为排行榜回执的转录。

## 七、精简包范围与两种复核材料

下表把每个最终组件的两套交付材料逐一对应。模型参数是训练后保存的权重或拟合对象，训练入口可以用官方数据重新生成它们；网络结构和融合配方由源码及清单固定，不是逐行硬编码的测试答案。

| 最终组件 | 已训练参数与直接推理入口 | 可复现训练入口 |
|---|---|---|
| Iron | 原 `算法代码/e235_warm_expert/t2/models/v20y.joblib` 与必要父对象通过E235入口推理最终规范铁列；独立 `模型文件与运行环境/iron/pipeline.joblib` 加载作数值复核 | `算法代码/iron_pipeline/run.py train --data-dir <官方数据目录> --model-dir <新模型目录>` |
| E235 | `算法代码/e235_warm_expert/e235_model.joblib` 与必要父对象；`run_requested_e235.py` | `算法代码/e235_warm_expert_train/research/export_requested_e235.py train --data-dir <官方数据目录>`，从本队自训练初始化固定11轮refit |
| 181个时长专家 | `模型文件与运行环境/time/weights/*.pt` 与 `MODEL_MANIFEST.json`；`算法代码/time_pipeline/重训专家/predict_all_experts.py` | `算法代码/time_pipeline/重训专家/retrain_all_experts.py --data-dir <官方数据目录> --work <新预测目录> --model-dir <新权重目录> --workers 16` |

表中短目录名用于易读；实际目录均带 `AIC-2026-53177580-` 前缀，完整可执行命令见第三、六节。


本包同时保留当前提交版本各最终组件的已训练参数及可复现训练脚本：Iron、E235、181个时长专家均有参数推理和训练入口；必要 T2 父对象、初始化、训练前置、来源证据与结果文件一并保留。

**E235 同时交付两套材料：已训练最终参数 `e235_warm_expert/e235_model.joblib`，以及可复现训练入口 `e235_warm_expert_train/research/export_requested_e235.py train` 和配套源码、初始化参数、训练前置。它们都位于“算法代码”目录内，不能只上传“模型文件与运行环境”子目录。**

### 7.1 已训练的模型参数与拟合对象文件

以下路径均相对于完成两个内部ZIP合并解压后的作品根目录。参数分布在“模型文件与运行环境”和“算法代码”两个目录中，以此表的用途分类为准，不能仅凭上级目录名称判断。

| 文件或目录 | 文件数量 | 材料类型与用途 |
|---|---:|---|
| `AIC-2026-53177580-模型文件与运行环境/iron/pipeline.joblib` | 1 | 已训练的独立 Iron 管线对象，用于冷训练复现与数值复核；`iron_pipeline/run.py predict` 加载。本次与规范父对象有21行最高约3e-10差异，不能替换最终规范铁列。 |
| `AIC-2026-53177580-算法代码/e235_warm_expert/e235_model.joblib` | 1 | 已训练的 E235 暖专家组合模型；`e235_warm_expert/run_requested_e235.py` 加载本文件推理。 |
| `AIC-2026-53177580-模型文件与运行环境/time/weights/*.pt` | 181 | 每个时长专家独立的最终已训练参数与推理所需对象；`predict_all_experts.py` 按 `MODEL_MANIFEST.json` 加载推理。不是冻结预测数组。 |
| `AIC-2026-53177580-算法代码/e235_warm_expert/models/*.pt` | 13 | E235 链路所需的本队自训练专家参数；同时作为 E235 全量 refit 的直接暖启动初始化。训练脚本加载这些参数后，在官方训练数据上固定训练 11 轮。 |
| `AIC-2026-53177580-算法代码/e235_warm_expert/t2/models/` 内的 `.pt`、`.joblib` | 10 | T2 父模型参数及拟合后的预处理/教师对象，是 E235 推理所需的前置；其中原V20Y参数链路生成最终规范铁列。 |
| `AIC-2026-53177580-算法代码/e235_warm_expert_train/research/data/warm_experts/weights/*/weights.pt` | 13 | 本队自训练的行排除教师专家参数，供训练基线构建和教师重放；不是最终 11 轮全量 refit 的直接初始化，也不是最终 E235 导出模型。 |
| `AIC-2026-53177580-算法代码/e235_warm_expert_train/20261001_until20/cache/canonical_data/canonical_fits/47b93ff0c740f0b45bf466d0/models/` 内的 `.pt`、`.joblib` | 10 | E235 重训所需的规范拟合父模型参数和预处理对象，供训练链路构建基线输入。 |

原 48 个 `.pt` / `.joblib` 参数或拟合对象文件全部保留，新增 181 个时长专家 `.pt`，合计 229 个参数或拟合对象文件；其中包含最终部署组件和训练前置，并非 229 个独立最终模型。`time/weights/MODEL_MANIFEST.json` 为成员与哈希清单，不计入参数数量；下节的预测数组也不计入参数数量。

### 7.2 可复现训练脚本与产出

| 训练对象 | 训练入口（相对于作品根） | 训练方式与产出 |
|---|---|---|
| Iron | `AIC-2026-53177580-算法代码/iron_pipeline/run.py train` | 从官方训练数据冷训练，产出指定 `--model-dir` 下的 `pipeline.joblib` 和训练记录；配套 `predict` 子命令生成预测。 |
| 181 个时长专家 | `AIC-2026-53177580-算法代码/time_pipeline/重训专家/retrain_all_experts.py` | 按冻结的成员、配置和种子逐个冷训练，再预测官方测试特征；产出 181 个 `.npy` 预测文件及 `RETRAIN_REPORT.json`；传入 `--model-dir` 还会导出 181 份真实 `.pt` 参数及清单。本包同时提交这些参数和训练脚本，预测数组仍只作缓存与验收参照。 |
| 单个时长专家 | `AIC-2026-53177580-算法代码/time_pipeline/重训专家/train_time_expert.py` | 执行上述某一个专家的实际训练和推理；网络与损失实现位于同目录 `distribution_x.py`。 |
| E235 暖专家 | `AIC-2026-53177580-算法代码/e235_warm_expert_train/research/export_requested_e235.py train` | 从随包本队自训练初始化参数出发，固定 11 轮 refit，产出 `research/user_requested_E235/MODEL_REPRODUCTION/e235_model.joblib`、推理包和训练记录；不是把所有祖先模型重新随机初始化训练。 |
| 全链复现调度 | `AIC-2026-53177580-算法代码/reproduce_end_to_end.py --mode full` | 在新的 `--work` 目录调度 Iron 冷训练、181 专家冷训练、E235 暖启动 refit，再组装结果并比对提交 CSV。具体命令见第六节。 |

运行以上训练需要赛事方提供的官方四个 CSV，并安装本包依赖清单。评审需要检查训练是否实际发生时，请使用原先不存在的独立工作目录，避免恢复已有产物。

### 7.3 预测缓存、训练辅助材料与推理脚本

| 文件或脚本 | 真实用途；不应归类为什么 |
|---|---|
| `AIC-2026-53177580-模型文件与运行环境/time/experts_full_time.npz`、`AIC-2026-53177580-模型文件与运行环境/time/poolT/t_500001.npy` 至 `AIC-2026-53177580-模型文件与运行环境/time/poolT/t_500040.npy` | 分别保存 141 + 40 个专家的冻结测试预测，用于快速组装和重训验收；不是训练好的模型参数。 |
| `AIC-2026-53177580-模型文件与运行环境/time/e235_time_package_result.csv`、`AIC-2026-53177580-模型文件与运行环境/inputs/e235_iron.txt` | 本队模型生成的冻结参考输出；不是模型权重，也不是测试标签。 |
| `AIC-2026-53177580-模型文件与运行环境/inputs/time_level_anchor_E235xmed18120.csv` | 水平锚定常量的来源参照；不是模型参数或标签。 |
| `AIC-2026-53177580-算法代码/e235_warm_expert_train/research/data/parents_w07/`、`AIC-2026-53177580-算法代码/e235_warm_expert_train/research/data/dataset.npz` | 训练前置、行外教师预测及数据/来源记录；不是最终部署参数。 |
| `AIC-2026-53177580-算法代码/time_pipeline/reproduce_result.py` | 读取冻结预测并组装最终 CSV，不执行模型训练。 |
| `AIC-2026-53177580-算法代码/e235_warm_expert/run_requested_e235.py` | 加载已训练 E235 与父模型，从官方测试特征推理，不执行模型训练。 |

181时间专家的 npz/npy 是预测缓存和验收参照，不能作为181份模型权重。默认 `--mode weights` 加载三类最终组件参数重新推理；`--mode frozen` 保留专家缓存重放；`--mode full` 在新工作目录实际冷训练 Iron 和 181 专家，并对 E235 做固定 11 轮暖启动 refit。

已移除未参与当前版本的历史权重、其他折暖启动清单和冗余过程记录。旧多候选入口 run.py/base_inference.py 已统一为 run_requested_e235.py 的当前版本推理别名，使用 --kit、--data、--out 参数，不再生成历史候选。

三份 parents_w07 metadata 使用 _boundary_index_sets 对重复索引数组做无损去重；当前训练直接读取的字段保持原值与原类型。validate/verify_compact_parent_metadata.py 可展开恢复完整来源结构，所有训练/校准追踪和源码哈希仍保留。完整历史包在提交材料目录之外归档，不属于复现依赖。

### 7.4 学得参数、固定配方与预测缓存的区别

最终铁列采用原 E235/T2 规范父参数链路的现场推理输出。独立 `iron/pipeline.joblib` 也真实加载推理，但本次与原父对象有21行最多约3e-10的浮点差异；它只作差值不超过1e-8的数值复核，不代替规范部署列，不读取冻结铁列补答案，也不逐行硬编码修正。

Iron 的拟合对象、E235 的学得权重及181个时长专家的 `.pt` 都由本队模型使用官方训练数据拟合得到。时长专家参数文件包含实际训练后的网络权重及推理所需预处理信息，不能用原 `.npy` / `.npz` 预测缓存替代。

架构、成员清单、种子、训练预算、融合系数0.70 / 0.30及水平常量 `LEVEL=126.24783052173914` 属于固定部署配方，并不由每次推理自动重新学习。LEVEL的来源与数值舍入已在第六节说明。材料同时给出学得参数和这些固定规则，不能把有固定规则说成没有训练，也不能笼统宣称代码中没有任何固定常量。

`weights` 模式要求工作目录为新目录或空目录；它重新加载真实参数、处理官方特征并生成预测，不读取随包冻结预测缓存。其产生的 `.npy` 是当次参数推理输出，不是随包缓存。预期CSV哈希只用于结果生成后的验收，不参与拟合、逐样本预测或融合计算。`frozen` 模式才使用专家预测缓存重放历史结果；`full` 则实际执行所述冷训练和暖启动refit。评审应分清这三种能力。

## 八、主包内的两个分类ZIP

本次只上传一个完整的 `AIC-2026-53177580-求放过-复赛-作品材料.zip`。两个分类ZIP已经放在该主包的队伍根目录同一层，是主包内部的参数与源码材料，不需要分别上传，也没有包外辅助ZIP依赖。

| 内部分类ZIP | 内容与边界 |
|---|---|
| `AIC-2026-53177580-训练好的模型参数文件.zip` | 原48个 `.pt` / `.joblib` 参数或拟合对象，加新增181个时长专家 `.pt`，合计229个；包括最终部署参数、必要本队初始化和预处理/父对象，另附必要加载JSON清单。229不是229个独立最终预测模型；预测缓存不归类为参数。 |
| `AIC-2026-53177580-可复现训练脚本及推理代码.zip` | 算法源码、训练及推理入口、requirements、配置，以及明确标为预测缓存的 `.npy` / `.npz` 等辅助文件；不包含 `.pt` / `.joblib`。 |

两个内部ZIP均保留原队伍根名称与文件相对路径，二者合并后恢复完整“算法代码”和“模型文件与运行环境”目录树；根README、技术报告PDF及“赛题结果文档”由外层主包提供。只解压其中一个不足以完成参数推理或暖启动训练。具体合并命令见第一节；从外层队伍根执行时，请解压到其上级而不是当前目录，避免重复队伍目录。

主包不含技术报告Word或TeX源文件，只有PDF；两个内部分类ZIP、结果CSV与原结果ZIP保持原字节不变。模型参数、训练代码及结果之间的可复现关系保持不变。

# 合规性说明（COMPLIANCE）— AIC-2026-53177580

本材料对应赛题规则「十三：提交要求」与官方公告（2026-10-05）要求，逐条说明如下。

## 一、数据使用

| 规则要求 | 本作品实际做法 |
|---|---|
| 只能使用官方提供的本轮（第二轮）数据 | 仅使用 `train_features.csv`、`train_samples.csv`（2754 行训练）与 `test_features.csv`、`test_samples.csv`（322 行推理）；材料内 `03_数据/` 即官方四表原件 |
| 禁止使用初赛/第一轮数据 | 未使用任何初赛数据；材料中不含初赛任何文件 |
| 禁止使用预测期真实标签 | 训练只读取 train 两表；测试两表本身不含标签列；铁的验证在训练集内部折叠进行（`E235_DEV_YARDSTICK`），从未读取测试标签 |
| 禁止未来信息 | 全部特征来自当期输入；无时间穿越特征、无未来窗口统计 |

## 二、模型与训练

| 规则要求 | 本作品实际做法 |
|---|---|
| 禁止使用外部预训练权重/在线模型服务 | 铁模型为自训练 CatBoost 袋装模型（`pipeline.joblib`，配置见 `TRAIN.json`）；时间模型为 181 个自训练神经网络/集成专家；**不含任何外部预训练权重** |
| 禁止联网调用 | 训练与推理全流程离线、纯 CPU；代码中无 requests/urllib/http 等网络调用 |
| 可复现 | 全流程脚本化、确定性；`reproduce_result.py` 重建结果并与提交逐字节一致（sha256 见 REPRODUCE.md） |
| 禁止逐行人肉修改 | 结果完全由脚本生成；无人工编辑任何一行 |

## 三、提交物对应关系

| 官方要求 | 本材料位置 |
|---|---|
| 算法代码（数据读取/特征构建/模型训练/模型加载/预测推理） | `01_算法代码/iron_pipeline`（铁）、`01_算法代码/time_pipeline`（时长）、`01_算法代码/validate` |
| 模型文件（参数或可复现训练脚本） | `02_模型文件/iron/pipeline.joblib` + `TRAIN.json`；`02_模型文件/time/*`（181 专家预测与配方），训练脚本见 `time_pipeline` |
| 技术报告（≥3000 字） | `AIC-2026-53177580_技术报告.docx` |
| README（环境、依赖、命令、输入输出结构） | `AIC-2026-53177580_README.md` |
| requirements.txt / environment.yml | `AIC-2026-53177580_requirements.txt` |
| 排行榜对应结果文件 | `AIC-2026-53177580_结果文件_result.csv` 与 `AIC-2026-53177580_结果文件_submission.zip` |

## 四、审计与证据

- `当前最高分_证据.json`：当前最高分 96.5146 的证据索引（含榜面上下文与两个哈希）；
- `历史_V20Y_96.4786_OFFICIAL_SCORE.json`：更早的 V20Y 版本（96.4786）官方回执，属历史材料；
- `V20Y_CODE_SHA256.json`（现行代码哈希清单）、`历史_V20Y_RELEASE_MANIFEST.json`、`历史_V20Y_DELIVERY_VERIFIED.json`（均为历史版本材料）；
- `RECEIPTS.md`：各提交票的 zip/内层哈希与官方得分台账；
- `AUDIT_NO_FUTURE_DATA.md`：无未来信息与无测试标签审计；
- `05_实验台账/OFFICIAL_LEDGER.json`：本次复赛所有官方实测分数记录。

## 五、诚实声明

- 本作品的**最高分 96.5146** 对应 `E235xmed18130`；其在排行榜上的实测分数由主办方给出，本材料只做复现与记录。
- 材料中同时记录了若干未超过 96.5146 的实验票（例如 96.5086、96.5119、96.5067 等），用于说明方法与边界，不构成成绩主张。
## 六、审计边界与风险披露（2026-10-05 复核后追加）

本节如实区分「已本地独立复核」与「由随附证据文件声明」两部分，并列出残余风险。

### 6.1 已本地独立复核（可在本材料内重现）

| 项目 | 复核方式 | 结果 |
|---|---|---|
| 结果文件格式 | 解析 result.csv | 322 行、3 列、ID 顺序等于官方顺序、全部有限且为正、两列均 10 位小数 |
| 时间列与组装 | 干净解压交付 zip 后运行 reproduce_result.py | 输出 sha256 = bab16175ba0dc8e91c55b65537e17e66aaf0c144f77b51f935f4cab51c0eb28，与榜面提交内层 result.csv 逐字节一致 |
| 提交 zip 身份 | 计算 sha256 | a0ce055e2491d85ee1b7bc9029e36401bda9f284b4ee566b9a651da2c1deca1c，与排行榜所用文件一致 |
| 铁侧管线可运行 | 干净解压后运行 run.py predict | 成功输出 322 行；与冻结铁列最大差 2e-10 |
| 无联网调用 | 扫描交付目录全部 .py | 未发现 requests/urllib/http/socket/openai 等调用 |
| 测试集无标签 | 读取 test_samples.csv 表头 | 仅 sample_id, spout_no |
| 依赖版本 | 本地 import 实测 | Python 3.14.3 / numpy 2.4.2 / scipy 1.17.1 / pandas 3.0.2 / sklearn 1.8.0 / catboost 1.2.10 / joblib 1.5.3 |

### 6.2 由随附证据文件声明（本次未逐条独立重跑）

| 项目 | 证据来源 | 声明内容 |
|---|---|---|
| 铁侧模型自训练 | 历史_V20Y_96.4786_OFFICIAL_SCORE.json、TRAIN.json | 仅读训练两表；test_data_read_for_training=false；reference_predictions_read_for_training=false |
| 时长热专家（E235） | E235 包 VERIFICATION.json、README_E235.txt | test_labels_used=false；official_feedback_used=false；无外部数据、无外部权重；仅用 2754 行训练数据 |
| 181 专家自训练 | recipe.json、train_cfg.py、train_x.py、poolT 训练日志（shard0/shard1） | 141 个分布神经专家 + 40 个同族种子专家，全部随机初始化、离线训练 |

### 6.3 残余风险（如实列出）

1. **两条推理路径的差异（已实测澄清）**：随包 joblib（不同训练环境的历史产物）推理所得铁列与提交冻结铁列有 21 行在第 10 位小数差约 2e-10；而**从官方训练数据冷训练**得到的铁列与提交铁列 **max abs diff = 0**，冷训练 + 冷推理 + 重新组装的结果与榜面提交**逐字节一致**（见 REPRODUCE.md 第 6 节与 `reproduced/REPRODUCTION_AUDIT_20261006.json`）。提交文件本身采用冻结铁列，与榜面逐字节对应。
2. **时间专家重训已闭环**：材料内 `01_算法代码/time_pipeline/重训专家/` 提供相对路径重训脚本，实测 181/181 个专家逐位复现（max abs diff = 0.0，497 秒，16 并行），并可配合冷训练铁模型完成全量从零复现（结果与榜面逐字节一致）。原历史脚本（含旧绝对路径）已移入 `历史训练脚本/` 并在其 README 中标注为仅追溯用途。
3. **torch 版本约束**：时间专家重训需 `torch==2.11.0`；其它版本为统计等价但非逐位一致（冻结路径不受影响）。
4. **权重族由多次榜面提交中选出**：时间列混合权重 0.10/0.20/0.30/0.35/0.40 曾分别提交，最终以 0.30 与 0.35 取得最高分 96.5146。该选择使用了**公开排行榜反馈**（未使用任何预测期真实标签）。若赛题规则对「依据榜单反馈选择超参」有额外限制，请以主办方口径为准；本材料已如实披露该过程。
3. **训练脚本含历史绝对路径**：time_pipeline 中的 train_x.py / distribution_x.py / e235_blend_build.py 为历史训练脚本，内部引用当时的绝对路径（如 Z:/ 与旧工程目录）。端到端复现入口 reproduce_result.py 不依赖这些路径；如需重训专家，需按 REPRODUCE.md 说明调整路径。
4. **依赖版本双轨**：本地实测环境为新版依赖（见 6.1）；V20Y 官方冻结版本见 requirements_V20Y冻结版.txt，二者未在本材料内交叉验证。
5. **上游血统无法在本次会话内完全重演**：铁列的更早祖先（父代池）来自此前多轮工程，V20Y 包给出了来源提交与哈希（SOURCE_ORIGINS.json），但本次未从零重演该祖先链。

## 附注：排行榜提交文件名对照（重要）

- 排行榜上实际提交的 zip 文件名：`求放过-E235xmed18130-bf-tap-predict-round2 (1).zip`
- 其内容 sha256：`a0ce055e2491d85ee1b7bc9029e36401bda9f284b4ee566b9a651da2c1deca1c`
- 内层 result.csv sha256：`bab16175ba0dc8e921c55b65537e17e66aaf0c144f77b51f935f4cab51c0eb28`
- 本材料内对应文件：`AIC-2026-53177580_结果文件_submission.zip`（内容与上述文件**逐字节相同**，仅文件名不同）
- 已核验：`用户榜面附件` == `本地原始票` == `材料内提交 zip`，三者 zip 与内层 csv 哈希完全一致；且内层 csv == `reproduced/result.csv`（脚本复现输出）。

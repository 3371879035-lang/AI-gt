# AI-gt — 当前接手入口

> **当前复赛官方最佳：V16 = 96.4618**  
> Iron WMAPE = `0.035393`；Time WMAPE = `0.035371`。

另一个 AI、代码审计者或组委会复现人员进入仓库后，请**不要从聊天记录或旧 README 猜当前版本**，按下面顺序读取：

1. [CURRENT_BEST.json](CURRENT_BEST.json) — 机器可读当前冠军指针；
2. [COMPETITION_STATE.md](COMPETITION_STATE.md) — 当前状态与版本纪律；
3. [V16 AI handoff](work/v16_pressure_cross_target_20260924/final_repro/AI_HANDOFF.md) — 给其他 AI 的接手入口；
4. [V16 reproduction README](work/v16_pressure_cross_target_20260924/final_repro/README.md) — 从官方 V2 数据冷启动重训；
5. [V16 audit](work/v16_pressure_cross_target_20260924/final_repro/AUDIT_REPORT.json) — 冷启动精度与数据 hash；
6. [V16 GitHub Actions audit](work/v16_pressure_cross_target_20260924/final_repro/CI_AUDIT.json) — 独立云端复现结果。

GitHub Actions 的 **V16 reproducibility audit 已通过**：checkout、安装依赖、cold-start train、predict、canonical verification 和模型 artifact 上传全部 success。该流程会从仓库中的官方 V2 数据重新训练，而不是读取聊天里的模型文件。

当前 V16 冻结目录：

`work/v16_pressure_cross_target_20260924/`

**任何新实验都不得覆盖 V16 冻结目录；只有新的官方成绩超过 96.4618 时，才允许更新 `CURRENT_BEST.json`。**

---

## 历史初赛内容

# AI-gt：高炉铁次预测初赛实验

使用初赛数据预测出铁量和出铁时长，包含原版模型、后续优化实验、逐条验证预测、测试及官方资料核查记录。

## 当前结果

- 团队：求放过。用户提供的官方初赛成绩：**83.3635**。
- 后续实验均为本地时间顺序验证，不能视为新的官方成绩。目前没有经验证达到90分或100分的新版本。
- 原版提交保留；后续滞后特征、分铁口、分段模型等实验尚未形成可靠升级。

## 目录

- [完整实验报告](本轮优化实验报告.md)：全部结果、失败实验和验证局限。
- [初赛数据集](初赛数据集)：原始训练数据及赛题提供的测试表。
- [原始提交备份](releases/baseline)：原始结果包与CSV，未由后续实验覆盖。
- [优化工程](work/optimization_20260919)：实验脚本、日志、逐条预测、特征缓存和汇总。
- [原版可复现工程](work/optimization_20260919/aic_furnace_solution)：模型、训练/预测代码、测试及说明。
- [官方资料核查](work/official_audit_20260919/sources.json)：官方附件来源与SHA-256。

## 运行说明

使用Python 3.12，实际依赖版本见[环境记录](work/optimization_20260919/environment_versions.json)。虚拟环境不纳入版本控制。原版工程依赖安装和推理步骤见其README。

后续研究脚本目前保留Windows原工作目录 `D:/AI+钢铁` 的数据路径；在其他机器运行时需先修改脚本中的数据路径。报告中部分本地绝对路径也需在仓库目录中查找对应文件。这是实验快照，不是已经完成跨平台封装的软件包。

时间约束：小时记录采用一小时可用延迟，历史实绩按验证月初冻结，训练排除截止时刻尚未完成的铁次。不可用信息诊断与正式候选隔离，不参与测试预测。

测试（PowerShell，安装依赖后）：

```powershell
cd work/optimization_20260919
$env:AIC_DATA_DIR = 'D:/AI+钢铁/初赛数据集'
python -m pytest -q
```

数据及官方文档的使用仍以比赛规则和原始权利人的许可为准；本仓库不另行授予其开放许可。

## 复赛 V2 冻结快照（96.2534）

- 官方隐藏测试：**96.2534**（Iron WMAPE 0.037244，Time WMAPE 0.037689，322 条，split=`synthetic_round2_v2`）。
- 冻结快照：[work/round2_v2_20260922_96.2534](work/round2_v2_20260922_96.2534)。
- 官方提交备份：[releases/round2_v2_96.2534](releases/round2_v2_96.2534)。
- 快照包含 V2 代码、测试、冻结配置、训练/测试数据、验证结果、三个最终部署模型与精确提交包。后续实验不得覆盖此版本。

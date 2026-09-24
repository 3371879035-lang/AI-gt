# AI-gt — 当前接手入口

> **当前复赛官方最佳：V17 = 96.4662**  
> Iron WMAPE = `0.035305`；Time WMAPE = `0.035371`。

另一个 AI、代码审计者或组委会复现人员进入仓库后，请不要从聊天记录或旧实验报告猜当前版本，按下面顺序读取：

1. [CURRENT_BEST.json](CURRENT_BEST.json) — 机器可读当前冠军指针；
2. [COMPETITION_STATE.md](COMPETITION_STATE.md) — 当前状态与版本纪律；
3. [V17 AI handoff](work/v17_bagged_latent_20260925/final_repro/AI_HANDOFF.md) — 给其他 AI 的接手入口；
4. [V17 reproduction README](work/v17_bagged_latent_20260925/final_repro/README.md) — 从官方 V2 数据冷启动重训；
5. [V17 CI audit](work/v17_bagged_latent_20260925/final_repro/CI_AUDIT.json) — 独立 Ubuntu 云端复现；
6. [历史版本索引](releases/DREAMRSI_INDEX.md)。

GitHub Actions 的 **V17 reproducibility audit 已通过**：cold-start train、predict、恢复精确提交 ZIP、数值核对和模型 artifact 上传全部 success。

当前 V17 冻结目录：

`work/v17_bagged_latent_20260925/`

精确提交：
- ZIP SHA-256: `d3c79b5edb850adae3b90ada7c4f699008b081479462dfb25f887d1e36bdf864`
- result.csv SHA-256: `946000cbb96147aa4f14e02b5e02978ed8405ad9fd093d85ebd67ef8eeee6888`

**任何新实验都不得覆盖 V17 冻结目录；只有新的官方成绩超过 96.4662 时，才允许更新 `CURRENT_BEST.json`。**

---

## 历史初赛内容

# AI-gt：高炉铁次预测初赛实验

使用初赛数据预测出铁量和出铁时长，包含原版模型、后续优化实验、逐条验证预测、测试及官方资料核查记录。

## 当前结果（历史初赛）

- 团队：求放过。用户提供的官方初赛成绩：**83.3635**。
- 此段为历史初赛记录，不代表当前复赛最佳。

## 目录

- [完整实验报告](本轮优化实验报告.md)：全部结果、失败实验和验证局限。
- [初赛数据集](初赛数据集)：原始训练数据及赛题提供的测试表。
- [原始提交备份](releases/baseline)：原始结果包与CSV。
- [优化工程](work/optimization_20260919)：实验脚本、日志、逐条预测、特征缓存和汇总。
- [原版可复现工程](work/optimization_20260919/aic_furnace_solution)：模型、训练/预测代码、测试及说明。
- [官方资料核查](work/official_audit_20260919/sources.json)：官方附件来源与SHA-256。

## 复赛 V2 冻结快照（历史）

- 官方隐藏测试：**96.2534**（Iron WMAPE 0.037244，Time WMAPE 0.037689，322 条，split=`synthetic_round2_v2`）。
- 冻结快照：[work/round2_v2_20260922_96.2534](work/round2_v2_20260922_96.2534)。
- V2 之后的正式版本状态以 `CURRENT_BEST.json` 和 `releases/DREAMRSI_INDEX.md` 为准。

数据及官方文档的使用仍以比赛规则和原始权利人的许可为准；本仓库不另行授予其开放许可。

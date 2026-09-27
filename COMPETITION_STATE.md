# 高炉铁次预测 — 当前事实源

更新：2026-09-27。当前冠军 **ProductAugmented_322：96.5067**，Iron WMAPE 0.035057，Time WMAPE 0.034810，322行。上一冠军 Night_SparseAttention_Half 为 96.5011，原工件保留。

最新回执：**AugmentedSparseJoint_322：96.5002，未晋级**；Iron 0.035057、Time 0.034940。相对当前冠军下降0.0065，冠军指针和提交包字节不变。[回执](work/structural_dream_20260927_r04_submission/official_feedback/OFFICIAL_SCORE.json) · [选择复盘](work/submission_review_20260927/REPORT.md) · [提交选择规则](SUBMISSION_SELECTION.md)。R04不再是未评分优先候选；R09未提交、线上表现未知。本轮只做历史审计，没有训练或自动上传。

[当前机器指针](CURRENT_BEST.json) · [精确提交ZIP](work/structural_dream_20260927_r03_submission/submission/求放过_ProductAugmented_322_submission.zip) · [官方回执](work/structural_dream_20260927_r03_submission/official_feedback/OFFICIAL_SCORE.json) · [复盘](work/structural_dream_20260927_r03_submission/README.md)。回执由用户提供；未独立查询排行榜。

Attention双目标外推94.0391，未晋级。新增神经权重尚未单独保存；新冠军独立冷复跑/CI尚未完成。以下为旧V20Y历史状态，不能作为新冠军复现证明。

---

# 高炉铁次预测 — 当前事实源

更新：2026-09-26。唯一机器冠军指针：[CURRENT_BEST.json](CURRENT_BEST.json)。

## 当前已评分最优

**V20Y_Iron2p5_V18E_Time：96.4786**

Iron WMAPE `0.035057`；Time WMAPE `0.035371`；synthetic_round2_v2，322行。

- 回执来源：用户在对话中给出的官方评测输出；未独立查询排行榜。
- answer SHA256：`ef2a5fa946f504b39e952c0d27875e0fd563e0800fdeaa6b85ea1dc82bcc03d7`
- 精确提交ZIP SHA256：`e20b9aa7fde0e1719cd7bdb27cf29492a362c1f4f413e52c7133831f5b5c3ee7`
- 精确CSV SHA256：`d6264a891299a8f846cd6e58e026b5ad44fa735f28d27b24391dcaafc25d8852`
- 完整归档：`work/v20y_final_20260926/`
- 配方：`I_Y=I_E+2.5*(I_A-I_E); T_Y=T_E`。

相对旧冠军96.4769增加0.0017，相对失败的V20X96.4731增加0.0055。Iron改善、Time恢复旧最优，不是两个目标同时严格进步，也不是已获新结构大幅升级。

## 复现已实际通过

GitHub Actions run **36237770251** 成功：固定祖先/数据校验、纯训练标签冷启动、另进程加载预测、逐ID数值校验、15测试、二进制模型和独立ZIP归档。

本地两次冷训练所得CSV一致；与原始提交最大绝对差约2.0009e-10。独立GitHub云端与原始提交最大差约3.0002e-10。核验绝对容差1e-8。重训CSV文本SHA不同，原始精确ZIP另存；恢复旧字节与新样本模型推理是两个不同入口。

仓库实际存在：源码、四个数据CSV、`models/pipeline.joblib`、`submission/result.csv`、`submission/submission.zip`、`V20Y_96_4786_Code_Model.zip`。仓库ZIP 5551136字节，SHA256 `e523f1394f42ed9806cd97301d549f081487bd76f35d9d16f07d54e683a9c98c`。

完整命令看归档README。代码模型交付不等于正式技术报告、队伍信息、上传命名或评委最终审核已完成。

## 其他状态保留

- V20X_Aggressive_Dual_2p5x：96.4731，Iron .035057、Time .035482，未晋级；回执见V20Y的OFFICIAL_SCORE.json。
- V19A_Iron_V18E_Time：96.4769，历史冠军，旧文件不变。
- V19A：96.4751；V18E：96.4745，历史版本。
- LEAF_LATENT_IRON_10：96.4759，未晋级。
- V19B原始版本未评分。V20X仅验证放大后的Time方向，不能自动给原始V19B赋分。
- V18F：撤回未提交，不是线上失败。

## 研究纪律

保留实测小收益与追求结构大收益同时进行。未经测试的后代维持未知；不能从若干区间下降推断更大外推权重必定有效。预测相关性不等于残差相关性；旧历史代理不是新纪录否决器。当前V2输入无时间轴，匿名编号不是时间，禁止混用旧数据。

历史已训模型为复现而重训，不等于恢复CatBoost的新搜索预算。官方汇总成绩不当作隐藏测试逐样本标签；代码测试通过不证明泛化或结构突破。

## 截止（沿用此前记录，未在本轮独立核验）

- 结果：2026-10-05 20:00
- 代码：2026-10-07 23:59

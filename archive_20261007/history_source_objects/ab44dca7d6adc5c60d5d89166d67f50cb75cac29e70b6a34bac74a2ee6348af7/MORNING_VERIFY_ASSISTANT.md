# MORNING VERIFY（助手执行，2026-09-30）— 依 Z:\MORNING_PLAN.md 清单

## 0) 执行范围
读取：MORNING_PLAN.md / READY.md / DASHBOARD_OVERNIGHT.md / INBOX_FOR_ASSISTANT.md；
逐条核对 ledger：overnight_rs{iron,t2_deep,t2_sweep,t2_grid,t2_grid2,time_kernel,time_reparam,cross_target,famA}、
dream_loop{absolute,squared}、t2_deep_dive{t2dd2,t2dd3}；真父代定义核对 driver/_common.py。

## 1) 逐条核对：每个 gate=True 记录的基线 + level（清单第 2 步）
| ledger | 记录数 | gate=True | 基线核对 | level 字段 | 最佳 Δ_time | 结论 |
|---|---|---|---|---|---|---|
| iron_ledger | 21 | 12 | 全部 baseline=hgb（代理） | 无 | -3.43e-05 | **VOID（S3）** |
| iron_ledger | （9 条 baseline=v20y_pipeline） | 0 | 真父代 | 无 | +1.15e-04 ~ +0.130 | 证伪 |
| t2_deep_ledger | 4 | 4 | 真父代（six-seed, _common.py） | **无** | -0.02964 | 不可 gate（无 level） |
| t2_sweep_ledger | 10 | 9 | 真父代 | **无** | -0.03130 | 不可 gate |
| t2_grid_ledger | 50 | 47 | 真父代 | **无** | -0.02384 | 不可 gate |
| t2_grid2_ledger | 132 | **0** | 真父代 | 无 | — | 自身判据不可满足 |
| time_kernel_ledger | 3 | 0 | — | 无 | +0.0186 | 证伪 |
| time_reparam_ledger | 6 | 0 | — | 有 | +0.559 | 证伪 |
| cross_target_ledger | 2 | 0 | — | 无 | +0.0109 | 证伪 |
| famA_ledger | 12 | 0 | — | 无 | +1.51 | 证伪 |
| dream_loop/absolute | 38 | 0 | — | 有(>0.6) | +7.91 | 证伪 |
| dream_loop/squared | 41 | 0 | — | 有(>0.6) | +2.46 | 证伪 |
| t2dd2_ledger（W07 家族） | 135 | 31 | 真父代 | **无** | **-0.031007** | gate 但 meets_S4=0/135 |
| t2dd3_ledger（带 level 的复跑） | 72 | 0 | 真父代 | 有 | -0.04701（level=0.0598） | level 超标 + 幅度未达 |

真父代核对：`Z:\driver\_common.py` L17-27，parent_t = B6 六种子（260927/28/31/32/33/34）在 dev0/1/2 上的均值 —— 确认 t2_* 家族打分用的就是真父代，不是 HGB 代理。

## 2) 预登记规则应用（清单第 3 步）
- **S1**：真父代 iron 臂通过？→ **否**（真父代 9 条全 gate=False；负增益 +1.15e-4 ~ +0.130）
- **S2**：真父代 iron 通过但幅度小？→ 否（连通过都没有）
- **S3**：只存在 HGB 代理基线的通过？→ **是**（12 条 gate=True 全 baseline=hgb，且 |Δ|~3e-5 < 1e-4）→ 按规则 VOID
- **S4**：time 侧通过（8/10+5/5 且 level<0.01s）？→ **否**。最佳候选 -0.031007 s，未达 ≤-0.05 s；且家族 ledger 无 level 字段 ⇒ 不满足有效性
- **S5**：09:30 前无通过 → **成立：0 valid passes**

## 3) 算数（秒 → 分数换算）
换算公式（用 T2 反推校验）：score = 100 − 50×(wmape_iron + wmape_time)；
铁列不变 ⇒ **Δscore = −50 × Δ_time**。
| 候选 | Δ_time | Δscore（若完美迁移） | S4 门槛 | 判定 |
|---|---|---|---|---|
| mdvA_w0.7_a0.5_k16（W07 冻结包） | -0.031007 | +1.55 | ≤-0.05 / ≥+2.50 | log only |
| k23_mae（t2_sweep 最佳） | -0.031297 | +1.56 | 同上 | log only（无 level） |
| add12_levelneutral | -0.029640 | +1.48 | 同上 | log only（无 level） |
| w0.80_a0.5_k23_robust（带 level） | -0.047008 | +2.35 | level≤0.01 | 拒（level=0.0598） |
| A4 官方回执（实测） | +0.000020 | **−0.001** | — | 官方迁移≈0 |

## 4) 判定
**0 valid passes；freeze = NO；不提交；T2（time 0.034711 / score 96.5116）保持。**
四个提前冻结的 zip（T2_LN / T2_LN23 / T2_A06 / T2_W07）原地不动，按规则不由我处置。

## 5) S5 复盘：今夜被证伪的 + 下一步候选机制
已证伪（9 类）：iron 核修正（真父代 0/6）、time 核修正（0/3）、HGB/GBM 独立基模型（+2.4s）、
跨目标 iron（0/10）、目标重参数化（0/10, +0.13~0.58s）、PC 迭代/RRSI 加权/池聚合（无水平中性）、
dream 两线（0/30+）、a4/a5 新成员搜索（380 轮同值=平台重复，无新信息）、HGB 代理通过（假阳性）。

下一步候选（按先验排序，需人决策）：
1. **训练结构不同的新神经成员**（与 six-seed/ProductAugmented 同强度）重做水平中性池化
   — 先验 0.25~0.35 击败 -0.05 bar：唯一正号方向，但当前只到门槛 ~60%，且跨折迁移未证。
2. **单次官方回执测试**（W07 或家族最佳）
   — 先验 0.3 迁移过半；反证：A4 形状类改动官方≈0（96.5106 < 96.5116）；正证：跨折一致 |t|≥2 尚未官方验证。成本=1 次提交，须用户授权。
3. **补 level 证据链**（把 level 写进 t2 家族 ledger 并重跑 gate）
   — 过程价值高、直接收益 0；不补则任何家族通过都按 invariant #3 不可采纳。
4. （备选）**引入新信息源/新特征**——所有廉价修正已死，新信息是唯一还有天花板的路径，成本最高。

## 6) 未做
未提交、未冻结、未删除、未改任何 ledger/READY.md/阈值、未启停任何产线。
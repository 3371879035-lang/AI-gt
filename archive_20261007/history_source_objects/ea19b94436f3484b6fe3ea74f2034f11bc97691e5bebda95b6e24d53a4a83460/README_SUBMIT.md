# 复赛提交包 — 最终说明（2026-10-05）

## 0. 官方要求（群公告）
- 复赛**结果文档**提交截止：**2026-10-05 20:00**
- 复赛**作品文档（代码+材料）**提交截止：**2026-10-07 23:59**
- 需把"排行榜对应最高得分的代码、作品相关材料，连同取得最高分的赛题结果文档"一并上传；
  作品材料文件夹用**百度网盘链接**上传。**成绩以排行榜中该队取得的最高得分为准**（多交取最高）。
- 不提交代码/作品 -> 判无效成绩（0 分）。

## 1. 三个结果文档（均为 `仅含 result.csv` 的 zip，322 行，id 顺序=官方顺序）
| 包 | zip sha256 | result.csv sha256 | 内容 |
|---|---|---|---|
| 求放过_FINAL_A_bf_tap_predict_round2.zip | 23d1b1e50de693f01bd2acee686a7619ca7ebbea73fc4973321bcf0d5713c579 | 117aae357959fcb8e34678a7d3dff6cfe975e763d8000eecba56afd4f0ee3ded | 铁=0.8现任+0.2诚实铁栈; 时间=0.90×SELF181中位+0.10×TabPFN2.5 |
| 求放过_FINAL_B_bf_tap_predict_round2.zip | c2a0a050e244b4cd4c2d4924a1bccaf3d4118412b6df066ab92959f54ad791c5 | 23bd4ce099040507f6107418ea8189f1c8f37b7bb0d3bafba0c3c8f2ae313bad | 同上铁; 时间=纯自训 181 专家中位数 |
| 求放过_FINAL_C_bf_tap_predict_round2.zip | b06091f48a5ee89fdc0c09a2bbbe2cec93e1d586ad93b0ca15b6949a2b548879 | 85017212877234fc66eb61bd28a77ffcdd1d4030aa37bf2c9e0993a79f8d9c54 | 铁=完全不动(与已计分 96.5136 那列逐字节相同); 时间=纯自训中位数 |

三个包都做了两次独立构建，zip 哈希完全一致（确定性）。

## 2. 本地证据（3 折官方公式，对齐口径）
铁（相对真 parent = w07 OOF，即官方 96.5136 那一列的铁）:
- 诚实铁栈量化集成 @w=0.20：dev0 +0.0028 / dev1 +0.0119 / dev2 +0.0047，均值 **+0.0064**，最差折 +0.0028。
- 对照：早期"+"0.013 的铁方案是训练/验证特征错配（已作废）。

时间（相对 181 自训专家中位数）:
- R2 = 0.90×中位 + 0.10×TabPFN2.5：dev0 +0.0013 / dev1 +0.0029 / dev2 +0.0003，均值 **+0.0015**，三折全为正。
- 旧 DUO141 配方在补齐 dev0 后是 dev0 **-0.0041**（之前是缺 dev0 造成的假象），已弃用。

## 3. 可复现性
- 铁：`iron11_full.py`（TabPFN 2.5 quantiles / small-samples，random_state=0，CPU）全量重训 -> 322 行预测。
- 时间：181 = 141(REPRO_KIT_POOL141，键值钉死) + 40(poolT seeds 500001..500040)；抽查 6 个种子重训 `max|d|=0` 完全一致。
- 组装：`build_final.py` + `cfg_FINAL_*.json` 两次运行哈希相同。
- TabPFN 权重可原位复现（repro_both：2.5 / 3.5 重跑 `max|d|=0.000e+00`）。

## 4. 仍需准备（10-07 前）
- 02_code_materials/：训练脚本、组装脚本、钉死的输入与哈希清单、复现 README、百度网盘链接。
---

## ⚠️ ASSISTANT AUDIT CORRECTION (2026-10-04 23:00, advisory only; no submission)

The time evidence in section 2 is measured **relative to the SELF181 median**, not relative to the W07/E235 parent. Direct measurement vs the W07 OOF parent (same formula, same folds) gives:

| time recipe | dev0 dS | dev1 dS | dev2 dS | mean | min |
|---|---:|---:|---:|---:|---:|
| SELF181 median (FINAL_B/C time) | **-0.0167** | +0.0177 | +0.0268 | +0.0093 | -0.0167 |
| R2 = 0.90*median + 0.10*TabPFN2.5 (FINAL_A time) | **-0.0154** | +0.0206 | +0.0271 | +0.0107 | -0.0154 |

So the time change is **mixed-sign across folds** (dev0 substantially worse; dev1/dev2 better), not a clean three-fold gain. The R2 `+0.0013/+0.0029/+0.0003` in §2 is the *add-on* over the median, not the gain over the current official parent.

Iron, in contrast, is genuinely all-fold positive in the local official formula (quant_aligned+small_raw @w=0.2): dev0 +0.0028 / dev1 +0.0119 / dev2 +0.0047, mean **+0.0064**, min +0.0028.

Combined net local dS vs W07 parent:

| ticket | dev0 | dev1 | dev2 | mean |
|---|---:|---:|---:|---:|
| FINAL_A (iron+R2 time) | **-0.0126** | +0.0324 | +0.0317 | +0.0172 |
| FINAL_B (iron+median time) | **-0.0139** | +0.0296 | +0.0315 | +0.0157 |
| FINAL_C (median time only) | **-0.0167** | +0.0177 | +0.0268 | +0.0093 |

Historical discriminator: locally cross-fold-consistent candidates transferred; locally mixed-sign candidates mostly regressed or did nothing. Therefore:

- The **iron component is the strongest all-fold evidence** in the final package.
- The **time component is mixed-sign** and should not be read as a clean 3/3 gain.
- If you want a cleaner probe, build an iron-only ticket: **new iron blend (0.8*E235 iron + 0.2*mean(i11full_quant_aligned, i11full_small_raw)) + E235 time column unchanged**. Its local dS is the iron row above (all folds positive). It isolates the mechanism that is actually 3/3 positive.
- FINAL_A remains the high-upside combined experiment; FINAL_B/C are time-only experiments with the mixed-sign caveat.
- Deployment rms vs E235: FINAL_A time 0.606 / iron 1.028; FINAL_B time 0.657 / iron 1.028; FINAL_C time 0.657 / iron unchanged. These are large redistributions; large-change history is 0/4. Treat them as aggressive probes, not clean wins.
- Highest-score rule means E235 96.5136 remains the floor. Do not auto-submit; user retains submission authority.
---

## ASSISTANT AUDIT NOTE 2 (2026-10-04 23:55) - BETTER RISK-ADJUSTED PROBES FOUND: SUBSET80

Direct comparison against the E235 fold predictions (not the SELF181 median) shows the `SUBSET80` blends are all-fold positive and much lower risk than FINAL_A/B/C:

| ticket | time rms vs E235 | dev0 dS | dev1 dS | dev2 dS | mean | min |
|---|---:|---:|---:|---:|---:|---:|
| SUBSET80w15 | 0.0977 | +0.0013 | +0.0051 | +0.0092 | +0.0052 | +0.0013 |
| SUBSET80w20 | 0.1302 | +0.0016 | +0.0066 | +0.0118 | +0.0067 | +0.0016 |
| SUBSET80w30 | 0.1953 | +0.0022 | +0.0094 | +0.0167 | +0.0094 | +0.0022 |
| E235xmed18130 | ~0.20 | +0.0003 | +0.0084 | +0.0137 | +0.0075 | +0.0003 |
| E235xmed18135 | 0.2300 | +0.0002 | +0.0096 | +0.0156 | +0.0085 | +0.0002 |
| FINAL_A (iron+R2) | 0.6064 | -0.0126 | +0.0324 | +0.0317 | +0.0172 | negative |

SUBSET80 tickets preserve the E235 iron column byte-for-byte; QA/reconstruction verified. Risk-adjusted recommendation: `SUBSET80w30` (highest expected, rms 0.195) or `SUBSET80w20/w15` (lower risk). E235 remains the floor. No auto-submission.
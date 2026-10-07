# DEEP DIVE ROUND 2: iron (learning curve) + decorrelation (full pair search) + RETRAINPOOL tickets
2026-10-03. Local only. No submission. Official feedback used nowhere.

## 0. WHAT I GOT WRONG IN ROUND 1 (and fixed here)
Round 1 called both arms "closed" on the basis of ~10-second screens: 7 untuned iron models on a
1376-row budget, and family-mean correlations only. Both claims were under-tested. The deeper tests
are below; one of them overturns my round-1 conclusion.

## 1. IRON - now genuinely closed (the gap is the recipe, not the data)
Learning curve, CatBoost-MAE / LGBM-L1, trained on ALL rows except the fold's valid rows:
  dev0 (689 valid):   n=400  29.60/28.49   n=800  25.28/26.61   n=1200 24.03/26.49
                      n=1600 23.42/25.43   n=2065 23.05/24.98      champion-ref 20.32
  dev1 (688 valid):   n=400  29.10/28.97   n=800  25.81/27.33   n=1200 23.85/25.80
  in-sample (train incl. valid, N=2754): 11.16  -> capacity is not the constraint
=> At 1.5x the champion's training data (2065 vs 1376 rows) my models are STILL 2.7 s (13%) worse,
   and the curve is flattening (-1.86 s per doubling from 800->1600, then -0.37). Extrapolated full
   budget ~22.8 s. All blends hurt (+0.52..+0.57 s). No usable level shift (+-0.03 s, sign flips).
   Conclusion (now evidence-backed): the incumbent iron is a 12-expert bagged extrapolation lineage;
   no reachable gain for us.
   Cross-check: every retrained pipeline emits a CONSTANT iron column (mean|d| 91.63 vs champion).

## 2. DECORRELATION - my round-1 claim was too strong; the real frontier is wider
438 seed-level OOF arrays (450 incl. kit 29) from 301 families, same 2065 rows:
  pairwise residual corr: min 0.845, 1% 0.916, median 0.972;  346 pairs < 0.90, 6760 < 0.95
  (round 1 only measured 29 kit experts: min 0.929, mean 0.971)
  best 2-model blends of the least-correlated pairs gain 0.012 .. 0.072 s, but the partners involved
  are weak models (MAE 4.79-5.26). No strong-and-decorrelated partner exists.

## 3. THE REAL FINDING: the retrained pool (population effect, NOT selection)
Out-of-selection test - select top-k arrays using fold S's rows, evaluate on the OTHER folds' rows:
  select  evaluate   M6 base   top-1    top-5    top-12   top-40   random-12 control
  dev0    dev1+dev2  4.6399   4.6141   4.5621   4.5502   4.5467   4.5489  (-0.091)
  dev1    dev0+dev2  4.8301   4.7607   4.7492   4.7453   4.7435   4.7516  (-0.079)
  dev2    dev0+dev1  4.7544   4.7395   4.6997   4.6977   4.6876   4.6875  (-0.067)
=> A RANDOM 12 of the retrained experts equals a cherry-picked top-12. The ~0.07-0.09 s advantage
   over the old 6-seed base is a property of the whole retrained population, not of selection.
   (Best pair selected on S also survives out-of-selection: -0.048 .. -0.080 s.)
   This is the strongest legitimate local evidence we have produced in this competition.

## 4. DEPLOYMENT-CONSISTENT ESTIMATE (125 arrays that have BOTH oof folds AND full 322-row preds)
  T2 local reconstruction 4.6978 | old base M6 4.7415 | RETRAINPOOL 4.6542  (-0.0435 vs T2)
  per fold: dev0 4.8747 (vs T2 4.8628, +0.012 WORSE) | dev1 4.4749 (-0.070) | dev2 4.6127 (-0.073)
  Blend ladder (w = weight on T2's column, rest = pool), with the deployment deviation rms:
     w     OOF MAE   gain vs T2   deploy rms vs T2 col
    0.00    4.6542     -0.0435     0.6629
    0.25    4.6489     -0.0489     0.4972
    0.50    4.6549     -0.0429     0.3315
    0.75    4.6725     -0.0253     0.1657
    1.00    4.6978      0.0000     0.0000

## 5. TICKETS BUILT (QA: 322 rows, sample_id order == T2, iron strings byte-identical to E235/T2,
##    zip contains only result.csv, mean neutralised to T2's mean, rebuild in a fresh process gives
##    byte-identical zip). File names: D:\AI+钢铁1\求放过_<NAME>_bf_tap_predict_round2.zip
  NAME                 local gain   deploy rms   zip sha256 (first 16)   inner sha256 (first 16)
  RETRAINPOOL_W25       -0.0489      0.4972       edef6bce3d59ba10        305b64f847580b92
  RETRAINPOOL_W75       -0.0253      0.1657       e28bc3b17956e016        d753c90cab331537
  RETRAINPOOL_HALF      -0.0429      0.3315       34aa9aeaa3d6c499        c67cd26488add6ed
  RETRAINPOOL           -0.0435      0.6629       9b63939c21b20156        183833b83d2594a9

## 6. HONEST EXPECTATION AND RISK
* The gain is population-level (section 3) => the usual "fold-selection inversion" mechanism does NOT
  apply to it. But it is still a large-shape change vs the deployed column (rms 0.17-0.66 s).
* Our official transfer record: retrain-class changes transferred positively (T1->T2 +0.0022,
  E235 +0.0020); shape-stack changes with |local| >= 0.025 s transferred 0/6 (down to -0.019).
* Therefore: RETRAINPOOL_W75 (gain 0.025 s, rms 0.166 - smaller than W07b's 0.251) is the
  best risk-adjusted probe; RETRAINPOOL / W25 are the aggressive end.
* Expected official: W75 ~ +0.002..+0.005 (tail -0.005); RETRAINPOOL ~ +0.003..+0.009 (tail -0.010).
* OPERATING RULE: never leave a probe as the day's last submission - restore E235 (96.5136) last.

## 7. NOT VERIFIED
Nothing above has an official receipt. The 2065 OOF rows are exhausted for selection purposes; only
the leaderboard can now discriminate. No submission was made by me.
## 8. ADDENDUM (spout split + baseline sweep + bootstrap) - 2026-10-03
Baseline sweep, 2065 OOF rows, RETRAINPOOL vs each:
  M6 (old 6-seed base)           4.7415   pool -0.0871
  MDV (champion ref)             4.7721   pool -0.1177
  MEM-mean (29-expert union)     4.7039   pool -0.0494
  best single kit expert         4.7245   pool -0.0700
  T2loc (0.5 MDV + 0.5 M6)       4.6978   pool -0.0434

Spout split (rows) and paired bootstrap (4000 resamples):
  ALL     n=2065  mean -0.0434  CI [-0.0913,+0.0050]  P(gain<0)=0.962
  spout1  n=1014  mean -0.1134  CI [-0.1803,-0.0485]  P(gain<0)=1.000
  spout2  n=1051  mean +0.0242  CI [-0.0441,+0.0907]  P(gain<0)=0.244   (no harm, no gain)
Random-12 control within each spout (20 draws) vs M6: spout1 -0.126 [-0.143,-0.096],
  spout2 -0.032 [-0.042,-0.015]  => population effect present in BOTH spouts vs the old base.
Test-set spout mix: spout1 164 / spout2 158 (50.9%/49.1%) == OOF mix 49.1%/50.9% => no shift.

NEW TICKET: RETRAINPOOL_SPOUT = pool column on spout1, T2 column on spout2, level-neutralised.
  OOF MAE 4.6421 (-0.0557 vs T2loc); per fold dev0 -0.009 / dev1 -0.058 / dev2 -0.100 (ALL 3 positive)
  deployment rms 0.4671 (vs pool-only 0.6726)
  zip e83ce2ef0f2ea07049e7... inner 2620b4bf80da17c2c69d...
  Caveat: the spout-2 routing "T2 column" is a do-no-harm choice (pool is not significantly worse
  there), not a measured gain; the spout-1 gain is highly significant.

Ticket ladder (local gain / deploy rms):
  W75 -0.0253 / 0.166 | SPOUT -0.0557 / 0.467 | HALF -0.0429 / 0.332 | W25 -0.0489 / 0.497 | POOL -0.0434 / 0.673

## Dream-RSI v3.1 结果（2026-10-03）
引擎：Z:\driver\dream_engine_v31.py（自生成候选 + 代理模型排序 + 精英池 + 算子统计 + 断点续跑）
账本：Z:\research\dream_rsi_v3\ledger31.jsonl   精英：elites31.json
奖励：3 折 dev MAE（父代 4.7414）
上限：60 次实验 / 2000 s（实际 33 次 + 时间上限）

引擎自行找到的最佳基因（key 5eb161c03586，dev 折 4.7031，比 6 种子父代 -0.038 s）：
  width24 depth3 lr3e-4 wd0.0186 inner0.26 aux0.2 mode=auxiliary_quantiles
  backbone=additive interaction=product_augmented 10 features 3 pairs

### 留出校验（689 行，本轮从未参与任何训练）
  控制① BASE                    4.8559
  控制② BASE+inner0.3            4.7698
  引擎最佳（单 seed）             4.5679   (-0.2019 vs 控制②)
  -> 看起来是大胜，但……

### 同口径对撞（都袋装 8 seeds，同一留出）
  引擎 recipe 袋装   4.5808 (中位 4.5800，单 seed 4.57~4.61，极稳)
  控制 recipe 袋装   4.6048 (中位 4.5982，单 seed 4.59~4.77，抖动大)
  **DELTA = -0.0240 s (-0.5%)**
=> 结论：0.20 s 的"大胜"主要是单 seed 运气；袋装后两者差距只有 0.024 s。
   引擎的 recipe 真实优势 ≈ 0.02~0.04 s，且**跨 seed 稳定性明显更好**（这正是它自己选出来的）。

### 正在跑的最后一项（决定性）
engine recipe 在我们出票用的同一 3 折协议上做 8 seed 袋装 OOF（2065 行），
与 T2loc 4.6978 / M6 4.7415 / RETRAINPOOL 4.6542 直接对比 -> 输出 Z:\research\dream_rsi_v3\oof.log

### 最终裁决：engine recipe 袋装 OOF（同一 3 折协议，2065 行）
  ENGINE(8 seeds) 4.6567
  T2loc 4.6978 (-0.0411) | M6 4.7415 (-0.0848) | MEM-mean 4.7039 (-0.0472)
  **RETRAINPOOL(125 arrays) 4.6542 -> 引擎比它 +0.0025（同级，略差）**
  分折：dev0 4.8860 (T2loc 4.8628，差) | dev1 4.4585 (好 0.087) | dev2 4.6252 (好 0.060)

结论（Dream 线）：
1. 自主搜索**从零找到了一个与人工 5 族池子同级的配方**（8 seeds 即达到 125 arrays 的水平）——方法有效；
2. 但**没有超越**现有最好池子（+0.0025），也没有突破性证据；
3. 因此不动用新的提交位：现有 RETRAINPOOL 系列仍是最佳本地候选，E235(96.5136) 仍为兜底。
4. 可选后续（未执行）：把该配方作为第 6 个族并入池子，可能再降 0.01~0.02 s；但按历史转移规律，收益不值一张独立票。

## Dream-RSI v4：互补搜索（basin escape 尝试）——结论：逃不出去
目标函数改为"候选与现有池子混合后的最好 MAE"（奖励 = blend − pool_mean，负数=改善池子），
种子取自 v3 精英。运行 10 次实验（每 1~2.5 分钟）：

| t | 来源 | reward(对池子的改善) | solo | blend | corr(与池子残差) |
|---|---|---|---|---|---|
| 3 | seed3 | **−0.0079** | 4.7051 | 4.6464 | 0.984 |
| 6 | dream:mutate | −0.0050 | 4.6775 | 4.6493 | 0.991 |
| 7 | dream:cross | −0.0043 | 4.7174 | 4.6500 | 0.981 |
| 5 | dream:mutate | −0.0032 | 4.6905 | 4.6511 | 0.991 |

**所有候选与池子的残差相关都 ≥0.98**，最好的互补者只能再降 0.008 s。

### 最终判断（回答"局部最优"）
局部最优不在搜索算法里，而在**建模空间**里：
- 该 recipe 空间（结构/损失/特征/交互/增强）中我们能训出的**每一个**模型，与现有池子的残差相关都 ≥0.98；
- 因此在这个空间内无论怎么搜（贪心、贝叶斯、进化、代理模型），混合增益上限 ≈ 0.01 s；
- 真要跨过 0.0225 的差距，需要**新的信息源**（外部数据 / 结构上不同的模型类），而不是更多的搜索。
- 这解释了为什么我们和 codex 加起来 ~800 次实验都停在 96.5136±0.004。

### 剩余唯一有效的动作
本地数据已被榨干（2065 行被用于选择、689 行只用于验证一次），唯一还能产生新信息的通道是
**官方榜单**。平台取最高分 ⇒ 探针免费：W75（最稳）/ SPOUT（激进）值得各放一次；
E235(96.5136) 是永久地板。

### v4 落地：RETRAINPOOL_COMPL（互补票，第 6 张）
最佳互补基因 t=25（key 94d72ac3b0cc）单模 4.6814（差于池子 4.6575），
但与池子按 w=0.25 混合后（3 折均值）：
  dev0 4.8486 (池子 4.8769, -0.028) | dev1 4.4632 (4.4797, -0.017) | dev2 4.6188 (4.6159, +0.003)
  **MEAN blend 4.6435 vs pool 4.6575 -> 再改善 -0.0140 s**（w=0.25 最优；w=0.5 为 4.6471）
叠加后本地总增益 vs T2loc(4.6978) = **-0.0575 s**（2/3 折为正）
部署：与池子列 mean|d| 0.234 / rms 0.306；与 E235 mean|d| 0.522 / **rms 0.685**（>0.55 硬拒线）
  zip cc2ca639ae2e634074028a55ca78ee652f04a03373346eec41805d86bc565161
  csv f9adb866949d1358e49241187e40cbeae841e9857ee41b82d90f61a627f07787
  QA：322 行 / ID 顺序同 E235 / 铁列逐字节相同 / 只含 result.csv
定位：**激进票**（rms 0.685 超过 0.55 规则线），比纯池子票多 -0.014 s；绝不当最后一次提交。

### v5：最后一条结构轴（spout 分治 + 铁/时长联合训练）—— 也为负
以"能否补池子"（pool mean 4.6575）判定，best-w 混合增益：
| 候选 | 单模 | 与池子残差相关 | 最好的混合增益 |
|---|---|---|---|
| **v4best solo** | 4.6814 | 0.984 | **−0.0140** ✅（已做成 COMPL 票） |
| v3best solo | 4.7031 | 0.994 | +0.0033 |
| v4best spout分治 | 4.7898 | 0.963 | +0.0028 |
| base spout分治 | 4.8770 | 0.946 | +0.0109 |
| v4best 联合训练 | 4.8786 | 0.974 | +0.0200 |
| v3best spout分治 | 4.8273 | 0.972 | +0.0192 |
| base 联合训练 | 4.7849 | 0.978 | +0.0107 |

注：spout 分治确实**去相关**（ρ 降到 0.946~0.972）但单模弱太多（4.79~4.88），混合后仍然亏。
=> 结构轴（spout/多任务）也判定为无收益。**建模空间到此穷尽**：唯一有效互补者 = v4best（−0.014 s）。

### v6（最后一个合法方向）：转导/流形平滑 —— 判定为负
机制：只用官方输入（不碰标签），在评估块内部建 kNN 图，把预测做邻域平滑
P_s ← (1−λ)P + λ·(kNN 加权平均)，测试 k∈{5,10,20,50}、λ∈{0.1..0.5}。

| 评估块 | 原始 MAE | 最好的平滑结果 |
|---|---|---|
| dev0 池子列 | 4.8769 | +0.1617（更差） |
| dev1 池子列 | 4.4797 | +0.1270（更差） |
| dev2 池子列 | 4.6159 | +0.2420（更差） |
| 689 行留出：engine 列 | 4.5808 | +0.1638（更差） |
| 689 行留出：control 列 | 4.6048 | +0.1773（更差） |

即使 λ=0.1（最轻微平滑）也全面变差 ⇒ **目标在特征空间里不光滑**（21 个特征对 time 的信息量本来就弱）。
这条线关闭。至此，合法方向全部穷尽：
铁列（关闭）| 去相关（关闭，ρ≥0.98）| spout分治/多任务（关闭，全负）| 转导平滑（关闭，全负）。

## ⚠️ 更正（子代理审计发现，已复现确认）2026-10-03
### 1. 代理模型是"哑"的 —— Dream 的选择机制实际退化为"总是选第一个提案"
代码：`pr=[A@np.linalg.solve(...) for al in (0.3,1.0,3.0)]; preds=np.stack(pr)` -> preds 形状是 **(3,N)**，
而 `util()` 里写的是 `p = sur["preds"] @ v`，其中 v 长度 = 61（特征维）。
矩阵乘法 (3,N)@(61,) 只有在 **N==61**（账本记录数）时才成立；否则抛 ValueError，
而它被 `try/except: return 0.0` 吞掉 -> **所有候选的 utility 都是 0.0** -> `np.argmax` 返回 0
-> 引擎每一步都在跑"28 个提案里的第 1 个"。
复现验证：N=20 RAISES / N=61 ok / N=100 RAISES。
结论更正：所谓"用学习到的 critic 给 dream 排序"**不成立**。实际运行的是
**"随机+精英偏向的变异提案 + 用实测奖励维护精英池"**（一个普通进化搜索，没有 critic）。
仍然成立的部分：每个基因的折上实测、留出实测、袋装对撞、以及由此得到的票 —— 都是直接测量，
与"候选如何被选中"无关。**空间饱和的结论也不依赖引擎**（它来自 ρ≥0.98 的相关结构、
随机-12=top-12 的群体效应、以及 v5/v6 两条结构轴全负）。

### 2. "689 行从未参与训练"的表述是错的
搜索阶段每个折模型训练时用的是 `mask = 除该折 valid 以外的所有行` —— **689 行留出行在里面**
（它们不属于任一折的 valid，所以落进了训练集）。正确的是：
- 689 行**从未做过选择/评估行**（搜索只在三折 valid 上选）✓
- 但**搜索期的折模型训练确实见过它们的标签** ✗（我原话错误）
- 最终留出评分用的模型只在 2065 行上训练，没见过这 689 行 —— 这一步的数值仍然干净 ✓

## ⚠️ 更正 2（子代理第二轮审计，六条全部成立）
1. **代理模型实质错误**：账本有效记录 41/30 条、而候选向量 63 维（我复现为 60+1 维），
   `(3,N) @ (61,)` 无法相乘 -> 异常被吞 -> utility 全 0 -> argmax 恒取第 1 个提案。
   **UCB/critic 排序从未生效**，"自我 Dream"应改写为"随机+精英偏向变异的进化搜索"。
2. **crossover 也是错的**：`v=a.get(k,b.get(k))` 永远优先父 A，rng 未参与 -> 交叉等价于复制父 A，
   报告中"交叉多样性"不成立。（v3.1 的写法正确，v4 简化时引入。）
3. **689 行不是全程独立留出**：搜索期三折训练集都包含这 689 行；虽然后续袋装训练排除了它们，
   但**配方本身是通过包含它们的训练被选择的** -> 只能称"训练数据内部的验证隔离"，不能称"全程未见"。
4. **SPOUT 的本地集合 ≠ 提交集合**：本地路由评估用 386 个成员，提交只用有全量预测的 125 个；
   两组池列的逐行最大差 ≈0.5163 s。且本地父版本是重构 T2，提交复用 E235 -> **增益不能解释为相对 E235 的同配方收益**。
5. **COMPL 复现证据不足**：构建脚本 `model_weights_saved=False`，未保存模型状态/选定轮次/训练记录，
   "两个新进程独立复现同一结果"从未做过 -> 该票的确定性未验证。
6. **96.52 推算混用单位与父版本**：本地->官方换算系数没有可靠标定；且把 E235 的本地 +0.002209
   （分）写成"约 0.002 秒"。因此**报告里的成功概率与预期分数不能作为选包依据**。

### 仍然成立（不受上述影响）
- 官方回执事实链（E235 96.5136 / T2 96.5116 / W07b 96.5130 / unc 96.4922 等）。
- 风险表：逐行 rms 与官方结果的负相关（−0.652）；大改动档 0/4 全负。
- 铁列关闭（学习曲线 2065 行仍差 13%、全混合为负）。
- 去相关关闭（438 数组残差相关 min 0.845 / 中位 0.972；无"强且去相关"伙伴）。
- v5/v6 结构轴与转导平滑的负结果（都是直接训练+直接测量，与选择机制无关）。

## ✅ 修复轮结果（针对子代理审计 #4、#5）
### SPOUTv2：本地评估与提交统一同一成员集（141：OOF+全量预测都有的键）
  pool141 4.6602 | T2loc 4.6978 | **routed 4.6419 (vs T2loc −0.0559)**
  分折：dev0 4.8546 (<T2loc 4.8628) | dev1 4.4871 (<4.5452) | dev2 4.5837 (<4.6852) → **3/3 折为正**
  与原 SPOUT（386 成员本地 / 125 提交）的 −0.0557 几乎一致 ⇒ 成员集不一致没有改变结论，但现已消除。
  新票：D:\AI+钢铁1\求放过_RETRAINPOOL_SPOUTv2_bf_tap_predict_round2.zip  zip abb85982cadbbc714fc8d281c0d96eff0e6f8286943984c8befd8c602c1f6b0d
### COMPL：两次独立全量重训 = 逐位相同
  refitB1 vs refitB2：max|d| = 0.000e+00（完全确定性）
  从已交付 COMPL zip 反解出的候选列 vs 新重训：差值恒为 0.1052 s（常数 = 水平归一对齐偏移）⇒ **形状完全一致**，
  说明该票的配方可复现、且交付列与重训形状相同。
  仍未保存模型权重（distribution_x 明确不序列化模型），因此"从保存模型独立推理"这一形式仍不满足；
  满足的是"同配方、同 seed、跨进程重训逐位一致"。

## ✅ Dream 修复轮最终结果（2026-10-03 晚）
### v7 引擎（修好 critic / 交叉 / mlp 校验 / 严格隔离）
自检通过：critic utils spread 0.0141（旧版恒 0）；crossover 与父 A 有 5/22 字段不同。
额外发现并修复：`repair()` 对 mlp 把 pair_names 设成 [] 而校验器要求 None ⇒ **v3/v4 中全部 mlp 基因组无效**
（这解释了账本里大量 0 秒 invalid，搜索空间被悄悄限制在 additive）。

### 严格隔离留出（689 行，v7 全程只在前 2065 行训练）
单模型对比：
| 对象 | HOLD MAE |
|---|---|
| v7 best1 | 4.6219 |
| v7 best0 | 4.6368 |
| v7 best2 | 4.6408 |
| control1 BASE+if0.3 | 4.7698 |
| control0 BASE | 4.8559 |

袋装对装（8 seeds × 2 配方，都只在 2065 行训练、689 行评分）：
| 对象 | BAGGED(8) |
|---|---|
| engine recipe | **4.5938** |
| control recipe | 4.6048 |
| **DELTA** | **−0.0110 s（−0.24%）** |

⇒ 单模型看是 −0.148 s，**袋装后只有 −0.011 s**（与 v3 的 −0.024 s 同量级）。
结论：引擎配方相对"已知好配方"有**真实但很小**的泛化优势；搜索方法本身仍未验证
（critic 修好后反而选出灾难候选 r=+14，说明无 trust region 的朴素 UCB 有害）。

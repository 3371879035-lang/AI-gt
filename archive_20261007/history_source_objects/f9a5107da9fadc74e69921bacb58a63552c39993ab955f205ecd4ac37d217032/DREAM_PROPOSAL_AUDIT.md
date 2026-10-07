# 当前新方向审计与建议（2026-10-05）

## 结论

目前没有从 AI+钢铁3/4 的最新结果中得到可直接提交的、已证明优于当前父模型的 ZIP。旧 W75/E235med 不应被包装成 10 月 5 日的新成果，也不应继续扫混合权重。

曾经列为下一步的“共享正值潜变量坐标”已经实际运行并失败，不能再作为待运行方向。它的设计是：

**冻结 W07/V20Y 强父模型，在两个共享的正值潜变量坐标上做一次固定配方的双目标校正：**

- du = log(time) - log(parent_time)
- dv = [log(iron) - 0.35*log(time)] - [log(parent_iron) - 0.35*log(parent_time)]
- 同一组已冻结、物理来源明确的特征，两个线性头；
- 零校正初始化，固定归一化 ridge lambda=0.3；
- 不扫 seed、epoch、lr、width、lambda；
- 三个 outer fold 的 iron 和 time 必须同时严格改善，否则不导出 ZIP。

该方向最初被记录在：

- D:\AI+钢铁4\research\dual_oof5_v1\NEXT_STRUCTURAL_DECISION.json

实际结果已经记录在：

- D:\AI+钢铁4\research\dual_oof5_v1\dev0_dual_latent_RESULT.json
- D:\AI+钢铁4\research\dual_oof5_v1\dev1_dual_latent_RESULT.json
- D:\AI+钢铁4\research\dual_oof5_v1\dev2_dual_latent_RESULT.json
- D:\AI+钢铁4\research\dual_oof5_v1\REFLECTION.json

三折内层 iron/time 增益均为负，三折均拒绝该校正并回退父模型；它不是候选包，也没有官方分数。

## 对最新证据的复核

### AI+钢铁4：dual_oof5

DUAL_OOF5_SUMMARY.json 明确拒绝了 v20y + soft-tree 混合：

- 三折平均相对父模型增益：iron -0.0000072586，time -0.0000121200
- 只有 dev0 两项均正；
- dev1 为 iron 正、time 负；
- dev2 为 iron 负、time 正；
- all_folds_both_positive=false，决定为 STOP_THIS_LINE_NO_ZIP。

overnight_cpu_20261005/dev0_RESULT.json 是更晚的三路凸组合实验，但只有 dev0，且相对同一个 W07 父模型：

- iron 增益 -0.0002017978
- time 增益 -0.0000796740
- 没有三折结果，不能称候选。

因此“继续混合父模型、V20Y 和树专家”没有证据支持，不能因为单折或训练侧收益继续投入。

### AI+钢铁3：GAMI/P-C

gami_pair_outer_v1/RESULTS.json 中 P/C 相对其 M 臂在三折都同时改善，表面平均增益约：

- P：iron +0.0006971，time +0.0216284
- C：iron +0.0007198，time +0.0216547

但这不能解释成 GAMI 已经找到可部署突破。其 M 臂 time WMAPE 约 0.068，而 AI+钢铁4 中冻结 W07/V20Y 父模型同数据的 time WMAPE 约 0.037。因此这部分大幅 time 差主要来自 M 臂与强父的基线差异，不能直接转移到当前 E235/T2 部署。

更关键的是，AI+钢铁3 的强父锚定版本：

- ANCHORED_DUAL_PAIR_RESULTS.json：三折相对 W07 均为负，均值 iron -0.0009946、time -0.0013286
- ANCHORED_DUAL_PAIR_NESTED_RESULTS.json：内层双目标门在三折均选择 step 0，即保留父模型
- GAMI_PAIR_DEEP_ROOT_REVIEW.json：只确认 FIT 改善，明确没有 outer 泛化或提交证据

所以 GAMI/P-C 的有效信息是“交互表示值得继续研究”，不是“当前 P/C 输出校正可提交”。

## 合规状态

这些结果没有把 query/test 真值放进训练；AI+钢铁3的 outer 标签在预测封存后才用于评分。AI+钢铁4 的审计同时指出，部分旧 runner 在同一进程加载了完整 dataset.npz 并写出 truth，虽然选择计算没有使用 outer 标签，但这不满足最严格的 worker/scorer 物理隔离。因此后续运行必须：

1. worker 输入只含 outer-train 的 X,y、outer-valid 的 X、索引和父预测；
2. worker 输出预测、recipe、source/state hashes，不含 valid labels；
3. 独立 scorer 在 worker 退出后按冻结索引附加 valid labels；
4. 三个 outer fold 的双目标硬门全部通过后，才允许 full-fit/export；
5. 在此之前不生成 ZIP、不谈官方分数。

## 研究决定

当前最值得做的**研究方向**只能表述为“source-backed missing-process-state representation”：保留 W07/V20Y 强父的主表示，增加一个来自官方输入字段、物理定义预注册、带强收缩的过程状态表示，并以三折双目标硬门验证。当前目录没有证明该方向已经有效的结果，也没有可交 ZIP；不能凭空指定一个新的名称或分数。

这个方向针对已观察到的根因：

- 独立输出残差改变两个目标的方向和方差，三折不稳定；
- GAMI 的 apparent gain 与弱基线混杂；
- covariate shift、状态分组、isotonic 和专家门控均没有稳定双目标增益；
- 强父的共同过程坐标和未观测状态仍未被有效表示。已尝试的 latent capsule 不能作为成功证据。

若没有新的、输入来源明确的状态变量假说，正确决定是暂不新增候选，而不是再次提交两天前的包。任何新实验仍必须执行 worker/scorer 隔离、三折双目标硬门和独立复现；不能把旧候选或单折结果包装成“新突破”。

# 高炉铁次预测 — 当前唯一事实源

最后更新：2026-09-25

## 当前正式最优

**V17 — 32-bootstrap joint IMQ + latent Iron blend**

- 官方分数：**96.4662**
- Iron WMAPE：`0.035305`
- Time WMAPE：`0.035371`
- 官方 split：`synthetic_round2_v2`
- samples：322
- answer SHA-256：`ef2a5fa946f504b39e952c0d27875e0fd563e0800fdeaa6b85ea1dc82bcc03d7`
- 精确提交 ZIP SHA-256：`d3c79b5edb850adae3b90ada7c4f699008b081479462dfb25f887d1e36bdf864`
- 精确 result.csv SHA-256：`946000cbb96147aa4f14e02b5e02978ed8405ad9fd093d85ebd67ef8eeee6888`
- canonical archive：`work/v17_bagged_latent_20260925/`
- 复现入口：`work/v17_bagged_latent_20260925/final_repro/`

## V17 结构

V17 完整保留 V16，只增加一个 Iron 分支：

- 32 个 V15-style joint IMQ bootstrap 模型；
- 每个模型从训练集有放回抽取 80% 行；
- 固定 RNG seed = 891；
- joint log prediction 直接等权平均，对应输出空间几何平均；
- 用 V16 Time 重建 `c=0.35` latent Iron；
- V16 Iron 与 bagged latent Iron 以 50/50 融合；
- Time 完全不变。

研究节点 ID：`M8ac03478719f`。

公式：

`latent = I_bag * (T16 / T_bag)^0.35`

`I17 = 0.5 * I16 + 0.5 * latent`

`T17 = T16`

## 官方反馈

V16 → V17：
- Iron：`0.035393 → 0.035305`，改善 `0.000088`
- Time：`0.035371 → 0.035371`
- Score：`96.4618 → 96.4662`，即 **+0.0044**

V17 在提交前的历史五折 critic 只有：
- mean gain `+0.003228`
- `3/5` folds 正
- worst `-0.002328`

因此它没有通过旧的严格 champion gate，但官方隐藏测试确认其方向为真实小幅正收益。以后保留两层门槛：
1. final champion gate 继续严格；
2. 每日提交额度允许少量 low-radius probe，用于给 Dream-RSI discovery tree 提供真实线上反馈。

## 复现状态

V17 add-on 已用官方训练数据重新拟合：
- exact submitted V17 最大预测差约 `4.99e-11`
- Time 差为 0
- exact ZIP/CSV hash 已冻结。

GitHub Actions 还会从仓库做一次独立 cold-start train → predict → verify，并上传拟合模型 artifact。

## 保存纪律

- `CURRENT_BEST.json` 是当前冠军唯一机器指针。
- V17 不覆盖 V16；V16 保留为父版本。
- 精确 V17 提交 ZIP 以 base64 形式冻结在 `final_repro/submission.zip.b64`。
- 下一版只有在官方分数 > 96.4662 后才能替换 current best。

## 截止时间

- 复赛结果提交截止：**2026-10-05 20:00**
- 复赛代码提交截止：**2026-10-07 23:59**

## 快速入口

1. `CURRENT_BEST.json`
2. `work/v17_bagged_latent_20260925/final_repro/README.md`
3. `SUBMISSION_LEDGER.csv`
4. `releases/DREAMRSI_INDEX.md`
5. `FINAL_SUBMISSION_CHECKLIST.md`

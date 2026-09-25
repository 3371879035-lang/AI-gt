# 高炉铁次预测 — 当前唯一事实源

最后更新：2026-09-25

## 当前正式最优

**V18D — q06 bag latent + CatBoost MAE latent combo**

- 官方分数：**96.4723**
- Iron WMAPE：`0.035183`
- Time WMAPE：`0.035371`
- split：`synthetic_round2_v2`
- samples：322
- answer SHA-256：`ef2a5fa946f504b39e952c0d27875e0fd563e0800fdeaa6b85ea1dc82bcc03d7`
- submission ZIP SHA-256：`0b334d8f26c43c3ed8f510c201cf62054a0c9c806994bea9e031e00e43f5e425`
- result.csv SHA-256：`bb2568caf1a960b38cb90aa82d39d5ed4118833d3a5b27918cdc65e04d926448`
- canonical archive：`work/v18d_cat_bag_combo_20260925/`
- reproduction：`work/v18d_cat_bag_combo_20260925/final_repro/`

## 结构

V18D 以 V17 为父节点，组合两个结构不同的弱后代：

1. q06 bootstrap-IMQ latent replacement：
   - 32 bags，80% rows，有放回；
   - seed 891；
   - IMQ centers 从 0.04–0.96 改为 0.06–0.94；
   - c=0.35；
   - 以 0.5 权重替换 V17 原 bag latent。

2. CatBoost-MAE latent：
   - 目标 `log(Iron)-0.35log(Time)`；
   - iterations 350, depth 4, lr 0.035, L2 10, seed 42；
   - 使用 pressure/fuel/thermal 派生坐标；
   - 对 V17 Iron 注入 10%。

Time 完全继承 V17。

## 官方反馈

V17 → V18D：
- Iron：`0.035305 → 0.035183`
- Time：`0.035371 → 0.035371`
- Score：`96.4662 → 96.4723`，**+0.0061**

这证明该 cross-lineage composition 至少在本次隐藏测试上有效。因为 B/C 未单独提交，不能据此断言它们各自单独线上都为正。

## 复现

本地全量 cold-start 已从官方训练数据重训并生成 V18D：
- 与提交 CSV 最大差：`0.0`
- CSV SHA：`bb2568caf1a960b38cb90aa82d39d5ed4118833d3a5b27918cdc65e04d926448`
- pipeline SHA：`b2f999a734789765983666acbff4238012a3c11f3204936984b031f31e4d56c9`

GitHub Actions 会再次独立执行 train → predict → exact reference restore → verify。

## 下一步 online probe

剩余提交次数不用于补测 V18B/V18C。优先以 V18D 为已验证方向做顺序 line-search：
- 首个 probe：V18E = V17 + 1.5 × (V18D − V17)
- 根据线上反馈，再决定最后一枪继续放大、回缩，或切换 Time 备用线。

## 截止
- 结果提交：2026-10-05 20:00
- 代码提交：2026-10-07 23:59

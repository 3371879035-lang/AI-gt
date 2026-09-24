# 高炉铁次预测 — 当前唯一事实源

最后更新：2026-09-24

## 当前正式最优

**V16 — pressure-decomposed Time + cross-target propagation**

- 官方分数：**96.4618**
- Iron WMAPE：`0.035393`
- Time WMAPE：`0.035371`
- 官方 split：`synthetic_round2_v2`
- samples：322
- answer SHA-256：`ef2a5fa946f504b39e952c0d27875e0fd563e0800fdeaa6b85ea1dc82bcc03d7`
- 精确提交 ZIP SHA-256：`97f28dafef6590a55ba8466ed869187e053c651cc0e63329980ef808466c3219`
- 精确 result.csv SHA-256：`d58c73ff0979067b80ab97d028776b1860c22d663efd078e6f0f1dfa58005bbd`
- canonical archive：`work/v16_pressure_cross_target_20260924/`
- 端到端复现入口：`work/v16_pressure_cross_target_20260924/final_repro/`

## 复现状态

V16 已经做过真实 cold-start audit：

1. 新目录复制复现工程；
2. 删除全部拟合模型；
3. 只提供官方 `train_samples.csv / train_features.csv / test_samples.csv / test_features.csv`；
4. 从头重训 V10 → 精确 V15 → V16；
5. 保存模型；
6. 重新加载模型；
7. 生成 322 条结果；
8. 与官方提交的 V16 `result.csv` 比较。

结果：
- cold-start V16 最大绝对差：`1.000444171950221e-10`
- 平均绝对差：`2.1584743654270625e-11`
- direct model-load V15 最大差：约 `5e-11`
- direct model-load V16 最大差：约 `1.2e-10`

历史 V15 复现误差的根因已经修复：V15 IMQ centers 的真实冻结契约是 **4%–96% 分位中心**，不是旧文档误写的 5%–95%。

因此，另一个 AI 或组委会不需要聊天记录即可依据 GitHub 的 `final_repro/README.md` 从官方数据重训并重现当前版本。

## V16 核心结构

V16 在 V15/V10 祖先上新增：
- total/upper/lower pressure difference 显式分解；
- P-spline Time 主函数；
- `coal_rate × all_quality`；
- `lower_press_diff × coke_rate`；
- `upper_press_diff × coke_rate`；
- Time 新分支固定 35%；
- 经已验证的 Iron–Time latent 通道反向传播给 Iron（`c=1.5`，传播权重 0.5）。

V15 → V16 官方改善：
- Iron：`0.035552 → 0.035393`
- Time：`0.035587 → 0.035371`
- Score：`96.4431 → 96.4618`，即 **+0.0187**。

## GitHub 保存纪律

- `CURRENT_BEST.json` 是机器读取的当前冠军唯一指针。
- 代码、参数、依赖、官方成绩、hash、冷启动证据必须随冠军冻结。
- 大型模型二进制可由 GitHub 中的代码从官方数据重建；本地 standalone code+model 包同时保存实际拟合模型。
- rejected branch 不删除。
- 后续版本不得覆盖 V16，只能创建新目录。

## 截止时间

最终提交前复核组委会最新通知：
- 复赛结果提交截止：**2026-10-05 20:00**
- 复赛代码提交截止：**2026-10-07 23:59**

## 快速入口

1. `CURRENT_BEST.json`
2. `work/v16_pressure_cross_target_20260924/final_repro/README.md`
3. `SUBMISSION_LEDGER.csv`
4. `releases/DREAMRSI_INDEX.md`
5. `FINAL_SUBMISSION_CHECKLIST.md`

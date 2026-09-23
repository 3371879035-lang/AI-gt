# 高炉铁次预测 — 当前唯一事实源

最后更新：2026-09-23

## 当前正式最优

**V13 — Matern32 joint / V10 descendant**

- 官方分数：**96.4345**
- Iron WMAPE：`0.035724`
- Time WMAPE：`0.035587`
- 官方 split：`synthetic_round2_v2`
- 精确提交 ZIP SHA-256：`abc1b17061c509addb6e4633302f5bf7c60fbca9efe502caa43cb31d93f57751`
- 精确 result.csv SHA-256：`660db5e4b654d141ede407c6bc62ac8613c4a38c9b1e072e3c2841058b619a2c`
- canonical archive：`work/greedy_parallel_v13_v15_20260924/`

**任何新版本在没有拿到更高官方分数前，都不能替换 CURRENT BEST。**

## 当前首选未提交候选

**V14_imq_joint**

- 归档：`work/greedy_parallel_v13_v15_20260924/`
- ZIP SHA-256：`0a7994afa56d52fd6cccd68b13984607c80a54f4be74807f17a4c33a8246fb36`
- 状态：**unscored**
- 本地证据：15/15 paired holdouts 优于 V10；直接对 V13/Matern 的本地比较中 IMQ 11/15 胜。

## 其它保留候选

- V9：`work/parallel_rsi_v10_20260923/V9/`，ZIP SHA `f605f06f51a8e96618f243931dac5820ef4ae89c7e83c29db790a98d1a6b88bc`
- V8：`work/parallel_rsi_v8_20260923/`，ZIP SHA `dc53ef89d7ad71c40c1479f48ee9ee1fc99a6ac8af5e90efe7203b5828192737`
- V7B：`work/rsi_tournament_20260923/V7B/`

## GitHub 保存纪律

- 代码、参数、依赖、状态、结果 SHA 与 exact submission ZIP 字节必须进仓库。
- 大型拟合模型二进制如果当前连接器无法直接上传，必须记录精确 SHA/大小，并保留可从官方训练数据重建的代码。
- 官方成绩只有收到平台返回后才能升级为 official。
- rejected branch 不删除。

## 截止时间

最终提交前复核组委会最新通知：
- 复赛结果提交截止：**2026-10-05 20:00**
- 复赛代码提交截止：**2026-10-07 23:59**

## 快速入口

1. 机器可读状态：`CURRENT_BEST.json`
2. 历史版本总表：`releases/DREAMRSI_INDEX.md`
3. 历史提交账本：`SUBMISSION_LEDGER.csv`
4. 截止前检查表：`FINAL_SUBMISSION_CHECKLIST.md`

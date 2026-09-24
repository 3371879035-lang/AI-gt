# 高炉铁次预测 — 当前唯一事实源

最后更新：2026-09-23

## 当前正式最优

**V15 — IMQ joint + fuel_rate×all_quality**

- 官方分数：**96.4431**
- Iron WMAPE：`0.035552`
- Time WMAPE：`0.035587`
- 官方 split：`synthetic_round2_v2`
- 精确提交 ZIP SHA-256：`26242cc01710d56dcab972ad5371d8cce6a482f4e945220381213d2c036587e8`
- 精确 result.csv SHA-256：`2aebac6929e2673b91dc77b1dcf4aded08b87bdc0b93dddd3bd80d9f4947bb98`
- canonical archive：`work/greedy_parallel_v13_v15_20260924/`

**任何新版本在没有拿到更高官方分数前，都不能替换 CURRENT BEST。**

## 当前首选未提交候选

**V15_imq_fuel_quality_pair**

- 归档：`work/greedy_parallel_v13_v15_20260924/`
- ZIP SHA-256：`26242cc01710d56dcab972ad5371d8cce6a482f4e945220381213d2c036587e8`
- 状态：**unscored**
- 更高风险：相对 V10 的 proposal+critic 为 10/10 正，但直接相对无 pair 的 IMQ 只有 5/10 胜。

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

## 2026-09-24 latest official
V15 improved only Iron relative to V14: 0.035591 -> 0.035552; Time stayed 0.035587. This validates the fuel_rate × all_quality sibling as a small real gain, not a new broad redesign.

## 2026-09-24 下一候选

**V16A_air_speed_delta — unscored**

- 路径：`work/v16_air_speed_20260924/`
- ZIP SHA-256：`14e423e48f8fbe76dc89a0dac986a5fa8afc1c5b09523ea9ed4e42f26d61b796`
- CSV SHA-256：`e0781e06be1fac6a1867c6076b00e950cfc81d6e75ae97d832b68149f3f137f5`
- 24/30 direct wins vs compact UC basis；两套 fresh audit 为 8/10、9/10。
- V17 air_speed 二阶交互未稳定超过 V16A，已 prune。
- V15 仍是 official best，V16A 在拿到官方分前不得升级为 best。

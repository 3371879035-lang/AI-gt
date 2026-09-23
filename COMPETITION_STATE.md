# 高炉铁次预测 — 当前唯一事实源

最后更新：2026-09-23

## 当前正式最优

**V7A — Dream-RSI × RRSI-v2 / SBCO**

- 官方分数：**96.3936**
- Iron WMAPE：`0.036118`
- Time WMAPE：`0.036010`
- 官方 split：`synthetic_round2_v2`
- 精确提交 ZIP SHA-256：`2195e118d5d2dd8b7ffcfb3cdb36a4d6e7cdeb0218aac4fc50365abf87a35654`
- 精确 result.csv SHA-256：`2988521bafa051c3b5dc7251916da3f8b102d4d99d635b442f5fa84a1a0601b9`
- canonical archive：`work/rsi_tournament_20260923/V7A/`
- audited end-to-end reproduction：`work/rsi_tournament_20260923/final_v7a_repro/`

**任何新版本在没有拿到更高官方分数前，都不能替换 CURRENT BEST。**

## 当前首选未提交候选

**V10_additive_mgm_joint**

- 归档：`work/parallel_rsi_v10_20260923/`
- exact submission ZIP：`work/parallel_rsi_v10_20260923/V10/submission.zip.b64`
- ZIP SHA-256：`72da38b63eda4092fe59e2da6596338c16d7b124d2630c303efab11302615246`
- result.csv SHA-256：`f46b1666bedae15fcfd38c61f26b799591b546d4bd5f2f9975347fd19a987e35`
- code-model recovery ZIP SHA-256：`2f0cd7876443b0b240baf40587d20b74be18bd66a769a930b5e2ba1029172e94`
- pipeline.joblib SHA-256：`9f359201612ab938c3f50b2910087a60667489327da26feb0ba2ec91214aa5b7`
- 状态：**unscored**，不能写成官方提升。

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

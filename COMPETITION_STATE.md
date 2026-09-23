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

**任何新版本在没有拿到更高官方分数前，都不能替换本页的 CURRENT BEST。**

## 当前候选

**V8_additive_dual — V7A + 分目标加性核岭回归，尚无官方成绩。**

- 归档：`work/parallel_rsi_v8_20260923/`
- 源码冻结 commit：`c8b18e7581e49f3ee0ec88f2366bb8fc015ddac8`
- 开发五折 pooled OOF：V7A 96.289033 → V8 96.333500。
- 配置冻结后的另一套五折：V7A 96.293767 → V8 96.332329，五折均正。
- 这些是同一批历史数据的复测，不是独立新测试集，不能预测或保证官方增益。
- 本轮没有调用官方提交。
- 精确提交 ZIP SHA-256：`dc53ef89d7ad71c40c1479f48ee9ee1fc99a6ac8af5e90efe7203b5828192737`
- result.csv SHA-256：`d9d3b493d773b0f9fd26b7cde36f94dfb6b28c8fa68dd5bbdf0ee610462400c5`
- GitHub 保存搜索/训练/推理源码、参数、主要逐折结果及附件哈希。实际模型二进制在本轮完整代码模型 ZIP 中，不要把哈希清单误当二进制已上传。

V7B — MGM latent-family 仍作为未提交旧候选保留：`work/rsi_tournament_20260923/V7B/`。

长期研究目标保持 97+；不是本轮成绩承诺。

## 截止时间

以下是既有记录，最终提交前应复核组委会最新通知：

- 复赛结果提交截止：**2026-10-05 20:00**
- 复赛代码提交截止：**2026-10-07 23:59**

## 最终交付原则

最终给组委会的代码模型包只放最终冠军版本，科研仓库保留完整谱系。最终包还需技术报告和独立环境复现验收。不要以一次本地分数或当前候选替换正式冠军。

## 快速入口

1. 机器可读状态：`CURRENT_BEST.json`
2. 历史版本总表：`releases/DREAMRSI_INDEX.md`
3. 历史提交账本：`SUBMISSION_LEDGER.csv`
4. 截止前检查表：`FINAL_SUBMISSION_CHECKLIST.md`
5. V8 训练/推理：`work/parallel_rsi_v8_20260923/code/deploy.py`

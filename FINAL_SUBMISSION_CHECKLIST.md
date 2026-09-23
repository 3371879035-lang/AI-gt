# 复赛最终提交检查表

> 原则：最后提交前只认 `CURRENT_BEST.json` 和 `COMPETITION_STATE.md`，不要凭聊天记录或本地文件名判断最终版本。

## A. 结果提交（截止 2026-10-05 20:00）

- [ ] 确认 `CURRENT_BEST.json` 中 version 与官方排行榜最高分一致
- [ ] 从 canonical archive 恢复精确 `result.csv`
- [ ] 重新计算 SHA-256，与账本完全一致
- [ ] ZIP 根目录仅有一个 `result.csv`
- [ ] 322 个 sample_id，无重复、无缺失、无 NaN/Inf、预测非负
- [ ] 文件命名按当时官方最新提交要求
- [ ] 上传后记录官方 WMAPE / score / answer_sha256
- [ ] 立即更新 GitHub status 和 ledger

## B. 代码模型提交（截止 2026-10-07 23:59）

- [ ] 以当前最终冠军版本重新生成一份干净 submission-ready 工程包
- [ ] 包含数据读取、训练、模型加载、预测完整代码
- [ ] 包含训练好的模型文件，或确保重训脚本完全可复现
- [ ] 包含 README
- [ ] 包含 requirements.txt / environment.yml
- [ ] 包含技术报告 PDF/Word（>=3000字）
- [ ] 在全新目录做 cold-start：
  - [ ] install deps
  - [ ] train
  - [ ] predict
  - [ ] compare with official result
- [ ] 再做 model-load-only inference 测试
- [ ] 冻结 PACKAGE_MANIFEST.json / SHA-256
- [ ] 将最终包文件名、SHA、Git commit 写回本检查表

## C. 禁止事项

- [ ] 不把 V4/V5 等 rejected branch 混进最终组委会包
- [ ] 不用“final_v2”“new_final”“最新.zip”这种含糊命名
- [ ] 不覆盖冻结版本，只创建新版本目录
- [ ] 不依赖聊天记录作为唯一来源

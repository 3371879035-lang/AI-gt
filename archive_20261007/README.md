# 六目录归档和决赛起点

- `round2_frozen_baseline/`：已验收复赛工程，完整训练代码、推理代码和已训练参数。
- `SOURCE_INDEX.jsonl`：六个目录全部已归档 Python/脚本/Markdown 文档的原始路径与源码位置。
- `history_source_objects/`：按 SHA256 去重的历史源码和报告。没有更改失败或正收益记录。
- `LOCAL_BACKUP_VERIFIED.json`：模型、数据、日志、历史实验分卷和索引的 SHA256。
- `environment_records/`：被清理依赖环境的版本记录。
- `GIT_REPOSITORIES.json`：各历史仓库原分支、引用、未提交状态和 bundle 对应表。
- `ARCHIVE_README.md`：分卷下载与恢复命令。

完整历史数据与大模型在本私有仓库 [archive-round2-20261007 Release](https://github.com/3371879035-lang/AI-gt/releases/tag/archive-round2-20261007)。独立复赛总包 `round2_submission_96.5146.zip` 与提交文件逐字节一致；这个数字仅是历史提交成绩。

原研究目录里的已安装第三方库与 Python 临时缓存不保存在分卷；模型参数、数据、失败实验、日志和可复现代码均保留。Git 内部存储以 bundles 保存具名分支/标签/远程引用；主工作区 `.git` 保留本地，包括 Codex 临时检查点。

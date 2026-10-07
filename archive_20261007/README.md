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

## 完成后的核验记录

- `REMOTE_BACKUP_VERIFIED.json`：57 个远端附件的大小与 SHA256 核验。
- `REMOTE_RESTORE_VERIFIED.json`：独立下载索引和分卷，恢复原复赛 ZIP，并核对其中结果 CSV。
- `CLEANUP_PLAN.json` 与 `CLEANUP_EXECUTION.json`：逐项备份依据、保留范围及 1,345 个清理目标的执行记录。
- `STAGING_CLEANUP_VERIFIED.json`：核对远端摘要后清理本地上传临时分卷。
- `整理完成报告.md` / `整理完成报告.json`：六目录前后大小、实测磁盘空间、保留路径，以及清理后重新加载模型参数生成的结果哈希。
- `archive_management_tools/`：本次整理脚本的留档。它们依赖本地管理目录及相应证据，不是直接在下载目录执行的入口；恢复历史文件应按 `ARCHIVE_README.md` 操作。

清理后再次运行冻结复赛工程，输出 322 行 CSV，与原提交逐字节一致。这次没有新增研究训练或自动提交比赛；已提交模型的独立复现重训记录另见 `expanded_submission_audit_20261007/`。

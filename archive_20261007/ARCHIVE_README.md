# 六个钢铁目录的私有归档

GitHub：`3371879035-lang/AI-gt`，私有仓库。

- 源码与目录索引：`codex/archive-round2-20261007` 分支的 `archive_20261007/`。
- 大文件与历史快照：`archive-round2-20261007` Release。
- 复赛原提交材料：`round2_submission_96.5146.zip`，文件 SHA256 `eca9ffc1d54246a8bfa2e85e3fd36f74fab06bc62e2043ed06345b83aacf86d3`。
- 结果 CSV SHA256：`bab16175ba0dc8e921c55b65537e17e66aaf0c144f77b51f935f4cab51c0eb28`，322 行。

## 备份格式

`steel_snapshot_index.zip` 内保存六目录逐文件原始路径、时间与 SHA256。`steel_objects_*.zip` 保存按内容去重的文件块；同名文件不强制合并，仅内容完全相同才去重。大于单块限制的文件可拆成若干块，恢复时逐块和整文件核对 SHA256。

`LOCAL_BACKUP_VERIFIED.json` 保存每个分卷的长度与 SHA256。上传后另有 `REMOTE_BACKUP_VERIFIED.json` 记录 GitHub 服务器端计算的 SHA256；若服务器摘要不可用，必须完整下载核对，不能只凭上传状态删除原件。

Python 虚拟环境、GPU 探测时安装的第三方依赖目录和 Python 字节码缓存不打包。环境包版本在 `environment_records/`。它们属于可重新安装的依赖，不是研究模型参数。主目录 `.git` 本地保留；各仓库具名分支、标签和远程引用另存为 Git bundles，工作文件与未提交修改在路径快照里。Codex 临时 Git 检查点不宣称已全部打包。

## 下载

登录有权限的 GitHub 账号后可从 Release 下载全部附件。也可以使用当前 Git 凭据助手：

```powershell
D:\python\python.exe download_archive.py --output D:\钢铁历史恢复\assets
```

私有下载需要仓库读取权限。脚本不会保存或打印账号令牌。

## 核验与恢复

```powershell
D:\python\python.exe restore_archive.py --assets D:\钢铁历史恢复\assets --verify-assets
D:\python\python.exe restore_archive.py --assets D:\钢铁历史恢复\assets --root AI+钢铁4 --output D:\钢铁历史恢复\原钢铁4
```

恢复目标必须是尚不存在的新目录；原目录不覆盖。可重复给出 `--root` 选择多个原目录；不指定则恢复所有归档路径。

恢复 Git 历史：先恢复 `__git_history__`，根据 `GIT_REPOSITORIES.json` 的对应表使用 `git clone <repository_NN.bundle> <new-repo>`，再按需要把文件快照复制到该新仓库。Git bundle 恢复与文件工作区恢复是不同步骤。

## 本地决赛入口

`D:\AI+钢铁\决赛` 保存冻结复赛工程、官方四表、实验和报告目录以及基线启动脚本。决赛新规则和数据尚未核对，这次整理没有新增研究训练、调分或比赛提交；已提交模型曾独立复现重训，审计证据另存。

原复赛最终 ZIP 继续保留在 `D:\AI+钢铁5\复赛提交文档`，不因历史归档而删除。

清理后的实测空间、逐项目标处理结果及重新推理的 CSV 哈希见同目录 `整理完成报告.md`。主仓库 `.git`、受版本管理的源码、复赛最终材料、官方数据与已验收的运行环境保留本地。

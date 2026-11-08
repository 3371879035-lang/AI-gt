# AI 钢铁最新源码与关键历史源码

按当前归档范围，本分支仅保存源代码、必要配置与运行说明，不上传模型权重、训练/测试数据、预测CSV、报告PDF、提交包或虚拟环境。

## 目录

- `current/`：当前半决赛重建版本的源代码、唯一配置、依赖清单及原运行说明。
- `history/reconstruction_source/`：Round17恢复过程的实现与实验脚本。
- `history/reconstruction_configs/`：结构搜索与数值约定的配置。
- `history/structural_milestones/`：Round0、Round8、Round13、Round16、已有Round17分支及Round18的部分原始源码。各Round17分支不能只凭同名文件混为一谈。
- `history/dreamrsi_source/`：此前探索框架的源码，不表示已获得预测增益。
- `SOURCE_MANIFEST.json`：本次上传源码的大小与SHA256。

当前源码对应最高分96.5566原结果的重建工作，不是找回了历史原模型。固定原R16、用原训练标签重训三个R17模块的实现已保留。模型、数据及完整可运行交付包仍保存在本地 `D:\钢铁归档_20261108\assets\steel-semifinal-current-20261108.zip`；运行需配合这些本地资产。本分支不是完整模型备份。

此前仓库的其他历史分支和已有Release保持不变。本次仅将刚新建的本次归档分支改为源码范围，没有改写既有研究分支。

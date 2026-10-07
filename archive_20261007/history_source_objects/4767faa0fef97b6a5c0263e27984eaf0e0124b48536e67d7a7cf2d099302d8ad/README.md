# 表示恢复的配对因果检查

这条有限路线在已经测出样本隐藏状态趋同的 actual row-only 模型上，分别改变独立原始查询读出与支持集标签角色。它没有下载外部权重，也不宣称新的通用算法或完整 TabPFN。

四个配对角色是绝对支持标签/关闭支路、绝对支持标签/启用支路、合法 FIT OOF 残差支持标签/关闭支路、残差支持标签/启用支路。首个角色引用既有实际 14336-step 完整轨迹，不重复训练；其余三个角色在三个开发折形成九条新链。

原主网络先以原种子初始化，随后所有角色分配同一个查询支路。支路为标准化的21个官方连续字段和真实类别 one-hot，经 Linear–GELU–Linear 输出；最后一层为零。关闭支路保持旧前向和短训练轨迹逐位一致。关闭角色的活跃容量较小，不能宣称等活跃容量。

查询输出仍是合法同 FIT 查询教师 Time 加上 FIT mean Time 乘网络残差。支持标签从 `(trueTime − FIT median Time)/FIT mean Time` 改为 `(trueTime − lawful FIT OOF teacher Time)/FIT mean Time`。FIT OOF 教师逐行排除该行，但使用其他 FIT 标签；因此它不是整个 episode 的端到端 honesty。真实外层和查询行仍从所有教师 FIT 和 memory 中排除。

worker 数据仅含 `fit_x, fit_y, fit_ids, query_x, query_ids`。独立 metric 进程在产物与身份门禁通过后读取 own-inner 真值，进行完成 checkpoint 的选择。继续训练恢复最新模型、AdamW、NumPy 和 Torch RNG；历史最好模型只是外部文件引用。原689、官方成绩和 outer 真值不进入这条编排的奖励。

预算保持原 risk、lr、seed、context、query 数量和 AdamW。每条链有8192步最低观察窗，之后由相邻及历史最佳完成 checkpoint 的真实配对损失差分配更深预算，32768是有限上限，不是训练已充分的保证。开发折曾经复用，相关候选的置信度也不等于独立确认。

共享资源管理是工程协议，不是研究策略学到的能力。两个 sibling driver 冻结同一 `resource_gate.py`，只检查各自登记的真实 PID/创建时间/exe/cmdline。统一 `WORKER_START.lock` 在短临界段中处理整机资源汇总、自己的已登记 worker 数、启动和 LIVE 写入；已存在或半写锁、身份读取不确定都拒绝新启动。此目录最多9 worker，两个新目录及已有 deep_v2 合计最多14，每 worker 单线程、Hidden/BelowNormal，CPU≤92%且空闲内存≥3GiB才启动。

`TESTS.json` 是10项模型工程证据，`RESOURCE_TESTS.json` 是6项资源协议证据；它们不是得分改善证据。`PRE_FREEZE_ENGINEERING_REPAIRS.json` 保存测试夹具的预冻结修正。只有 root 审查真实 READY 后才启动深训；本文件准备时没有新增长训练。

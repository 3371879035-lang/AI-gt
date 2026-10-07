# Future readiness controller v2 — SOURCE ONLY

此版本只修工程状态机，不改变任何科学模型、配方或已冻结 A 源码。没有生产启动器，没有真实子进程、训练、目标读取或模型加载。旧目录和失败报告保持原样。

旧版本注入复现：完全一致的既有 PID/create_time/exe/cmdline 被接受为 LAUNCHED；推进时钟令 60 秒队列变成 61 秒。GENERATED_REPORT.json 保留旧文件逐一哈希及复现结果。

修复：新增必须注入的 process_inventory 和 epoch_clock。控制器在独占 START 前自行读取完整身份清单，再读取 Unix epoch 时间，并产生唯一 nonce。该观察绑定进入 ledger 和 START。返回必须是严格的 identity/intent_id/nonce 三字段凭据；控制器拒绝启动前已有的 PID、早于观察时间的创建时间、ledger 已有身份及意图凭据不匹配，然后通过 process_lookup 重读 PID/create/exe/cmd 确认。caller 的 fresh=True 等布尔声明无效。PID 在快照后重用即使合法也保守拒绝；身份不可确认保留 START、资源预留与不确定状态，绝不自动重试 fit。

队列使用一个 clock 样本同时生成 enqueued_at 和 deadline；因此 deadline-enqueued_at 恰为 wait_seconds，且 wait_seconds<=60。clock 必须由可信适配器提供单调时钟；本修复没有声称全局回拨检测。超时处理仍依赖定期 tick，并非后台定时器。

生产边界：注入的 inventory 必须是完整进程清单，epoch_clock 与 process creation 使用同一 Unix epoch 时间域，process_lookup 与 launcher 必须是 root 审阅的系统适配器。core 无法认证恶意适配器伪造的清单或时间、也不能从 nonce 单独证明操作系统实际 spawn。root_gate/hash_reader 仍需 root-owned 不可变 allowlist/bootstrap，JSON 或 caller 布尔本身不认证 root。未提供这些适配器；生产批准 DEFERRED。

资源：保留动态 CPU<=min(20,logical-2)、每 learner native_threads=1、5GiB 预留和5.9GiB preimport admission。core 使用保守预留，不声称实时操作系统 quota；实际 helper 必须继续 runtime guard。两阶段持久化、四状态零 fit cold receipt、FIFO 和独占 START 原契约保留。

测试：47 项纯标准库注入测试。FileLedger 仍只覆盖同进程多句柄/线程；未声称跨进程或断电证明。测试写入本目录报告和临时 ledger，不调用 subprocess 或真实 OS 进程查询。没有 fit/import 数值包。运行 validate_generated.py 会生成同类报告；本交付之后未经 root 审阅不可生产运行。

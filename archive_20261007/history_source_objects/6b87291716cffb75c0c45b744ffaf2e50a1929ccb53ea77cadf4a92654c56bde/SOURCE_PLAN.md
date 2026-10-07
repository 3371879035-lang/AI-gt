# Fishr runtime v2 — mechanical source only

科学 main.py 与旧16367f helper保持原字节。runtime_v2/science/main.py 是63e27f科学源逐字节复制，gate前后同时绑定原件/副本，不改任何训练函数、预算或标签边界。原worker selection→ownrefit仍4calls，每128全量updates，总<=512。外层y必须NaN，Iron保持原parent；两fit stages 的全部selected/terminal模型、inputs、expected、曲线/settings/诊断先持久化，再作辅助断言。

参考root已批准frozen_companion_fixed26_767640b47ce4的有限reservation：根目录OWNED_START_RESERVATIONS kernel lock包住reconcile/admit/intent/Popen/真实identity登记。Fishr无实际profile，每worker固定1.4GiB，不借用companion .7GiB。可用内存减当前live RSS尚未实际化的reservation后仍保留5GiB，preimport5.9；CPU测量加pendingnative<=min(20,logical-2)。nonce写进实际argv、create_time>=intent、exe/cmd精确匹配；worker在数值import前验证返回PID/create/exe/cmd、nonce、helper/sciencehash及1.4预算。未知identity/launch异常保留reservation，不自动重训。

pair只启动--fit-arm，fit child保存两阶段并返回，不调用cold。两child退出且code0后，逐臂--resume-cold串行完成4states，共8fresh。resume必须证明原fitworker退出、hash持久化齐全、同armmutex；实际cold child另持有根目录R GLOBAL_COLD_EXECUTION_MUTEX内核handle，不能靠父metadata假释放。唯一attempt+INTENT/START+PIDcreateexe/cmd+receipt绑定延续v3。退出不等于冷验证成功。若资源不足保留有限pending/DEFERRED，不启动额外配方任务。

首次FAILURE.json用exclusive创建，后续失败写唯一FAILURE_attempt，不覆盖首证据；fit日志在真正reserve/admit后的Popen closure用exclusive创建，资源defer不截断日志。旧失败/日志和原science/冻结源未改。

纯stdlib17组生成合同通过：14reservation/identity/resources/failure/staticorder，3fake阶段持久化/篡改/boundary。锁注入、假PID/资源；不是实际多进程或OS配额证据。实际 Windows kernel并发、worker/目标解码、模型冷加载、8freshchild均DEFERRED。没有本runtime ROOT_GATE.json，未启动子进程，未fit、读取官方标签或加载实际模型。

root必须亲读helper/diff及manifest后另写runtime_v2/ROOT_GATE.json；gate需要新helperhash、science原副本和全部runtime文件与原parent4678/v3/parentworld/intervalreview/input绑定。root approval不由本作者构造，任何真实执行仍禁止。

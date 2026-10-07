"""Register an actually frozen and launched origin, preserving other tasks."""
from datetime import datetime, timezone, timedelta
from common import ROOT, read, write, sha

phase = ROOT/'oblivious_origin_v15'
session = read(phase/'SESSION.json'); checks = read(phase/'TESTS.json')
actual = read(phase/'ACTUAL_PRE_FREEZE_GATE.json'); driver = read(phase/'DRIVER.json')['identity']
if not checks['passed'] or checks['tests'] != 24 or not actual['passed']:
    raise ValueError('Real gates required')
now = datetime.now(timezone(timedelta(hours=8))).isoformat()
current = read(ROOT/'CURRENT_PHASE.json')
current.update(phase='oblivious_origin_v15', controller=str(phase/'controller.py'), driver=driver,
               status='independently_frozen_oblivious_routing_training_started', updated=now,
               previous_actual_jobs_completed_and_reviewed=561,
               actual_counts_at_handoff=None, engineering_tests=checks, engineering_tests_passed=24,
               frozen_session_sha256=sha(phase/'SESSION.json'), session_sha256=sha(phase/'SESSION.json'),
               model_source_sha256=session['sources']['node_model.py'], driver_normal_ended=False,
               next_origin_real_training_started=True,
               next_independent_origin_proposal=str(ROOT/'OBLIVIOUS_ROUTING_ORIGIN_PROPOSAL.json'),
               next_cause_proposal=str(ROOT/'OBLIVIOUS_ROUTING_ORIGIN_PROPOSAL.json'))
for stale in ('completed_inner', 'completed_outer', 'failures'):
    current.pop(stale, None)
write(ROOT/'CURRENT_PHASE.json', current)
proposal = read(ROOT/'OBLIVIOUS_ROUTING_ORIGIN_PROPOSAL.json')
proposal.update(status='checked_actual_FIT_controls_independently_frozen_training_started', implemented=True,
                engineering_checked=True, independently_frozen=True, training_started=True,
                actual_phase=str(phase), actual_graph_configs=session['grammar'],
                direct_Time_scope='Time is learned jointly with Iron in direct dual heads; no separate inherited-Iron direct model',
                engineering_tests=checks, actual_control_gate_sha256=sha(phase/'ACTUAL_PRE_FREEZE_GATE.json'),
                frozen_session_sha256=sha(phase/'SESSION.json'), driver=driver)
write(ROOT/'OBLIVIOUS_ROUTING_ORIGIN_PROPOSAL.json', proposal)
prefix = '''最新阶段覆盖：oblivious_origin_v15已通过24源工程tests+24phase tests及三个真实FIT折短控制。entmax概率/梯度、decision-table枚举、固定路由与可学路由初始函数exact、零残差T2exact、真实routing梯度/运动、query扰动隔离、保存加载通过。实际旧森林短控制按已冻结v11源复现；首次helper历史文件名错误在任何FIT访问与freeze前修正，见OBLIVIOUS_PRE_FREEZE_REPAIR，不当模型负结果。独立freeze后启动controller.py run；DRIVER.json记录真实身份，优先绝对controller.py snapshot，不重复。初始21任务含三强ctrl和fixed/learned direct双目标/Time残差；own-inner反馈Bayesian随后排序两个未见hierarchical direct/residual分支，预计27inner+按角色dedup的blind outer，未完成不能称完成。

新表示为32个depth3可微oblivious tables，entmax1.5 selector/二元比较/可学叶；hierarchy每层16共32，参数数不同明示，不冒称同容量。FIT99quantile normal transform及FIT-only阈值/scale初始化。固定AdamW/originalunit MAE/64有限epochs有别于完整NODE作者训练，不用external weights。Direct dual只读raw22（物理忽略NaN parent slots）；Time残差使用真实row-excludedFIT OOF与same-FIT query父，oldIronexact。不把输入中可见父或v12 in-sample权重冒OOF。

完成后先运行root audit_oblivious_v15.py，再亲读全部RESULT与曲线、fixed/learned相同checkpoint路径、真实selector/threshold运动与routing梯度、概率质量、叶RMS、floorfraction、FIT/selectiongap、actual strongest父子与replay。全部blind source/data/model/predhash及六旧森林inner/actualT2outer先过PRE_METRIC_GATE才读outertruth。有效负结果换实质监督/表示/起点，不扫这组table count/depth/seed/epoch；协议错修复并排除无效证据。有限Bayesian排序真实feedback，不声称完整DreamRSI/RRSI；related replay/noise-floor未校准，terminal相同不宣传policy提升。

此前561actual unique jobs全部完成rootreview（含controls/refits不是561算法），v14 SAM/ASAM线未稳定胜强本地父且正常结束，禁止重启或扫rho/eta。C063 actual同fold源码仍缺，官方96.5134只记录、不与local相减。当前没有新的合格提交ZIP；已完整导出magnitude_time4/dual12工程有效但未证明胜C063。

'''
contract = '''监督本对话 D:\\AI+钢铁 的10月2日研究至北京时间22:00，每半小时短检查，不循环等待。id=10-1-20。只用D:\\python\\python.exe -X utf8 -B。禁止访问/干预D:\\AI+钢铁1、D:\\AI+钢铁2、dream-rsi-2或其他AI进程；只核对自己的DRIVER PID/create/exe/cmdline，CPU/RAM只读整机汇总，不枚举他人cmdline。
先读bold_search_20261002的SUPERVISOR、SETTINGS、CURRENT_PHASE、PHASES_REVIEWED和最新proposal/review，以实际文件为准。正常完成driver不恢复；在训无结果不是效果失败。合理新假说可用空余资源并行独立实现、测试、freeze，不必等整批；无新证据结束短检查、不循环等待。CPU<75%、freeRAM>4.5GB才start，max10且<=physicalcores-4，每worker1thread；不改在训snapshot、不停其他任务。
仅官方训练数据/本地自训模型。禁止external data/pretrained、online inference、test反推标签、匿名ID假时序、逐行改预测、RL、收费API、云GPU、比赛自动上传。TabPFN只借鉴结构。query/outer truth物理缺席teacher/worker/optimizer/refit/inference，own-inner只选完成checkpoint，先freeze graph/config/epoch再blindouter。开发折复用明示，原689不进探索reward；官方分不作fit/epoch/policy reward/校准。父比较用actual同fold同recipe版本；不可用全量部署teacher冒折内teacher或测试CSV充对照。
维护reviewed_jobs与实测因果proposal。Codex诊断/实现机制，本地Bayesian吸收自己同fold真实inner反馈排序有限结构并回放已发生树；未见arm不造分，有限grammar exhaustion不是learned stop，related worlds和noise-floor未校准如实报告，不声称完整论文/任意源码自研究。
20:30冻结确认完整导出优先，21:00不新探索，22:00交付自足总结、真实完整ZIP绝对位置、source/recipe/hash/复现与local限制，不足5个直说。full_export_v7的time4/dual12有2754headFIT+322unlabeled推理与freshprocess exact，但旧父没本轮重训，OOF teacher1836/queryteacher2754差要明示，未证明胜C063。新head仅actual inner冻结来源才能fulltrain/export；原689最后确认仅针对提前固定少量完整候选，不回灌搜索/调mix。
按授权隔离Gitindex，以最新actualremote父快进推codex/bold-search-20261002，保护main HEAD/index/他人脏修改，source+aggregate only，不公开rows/labels/models/predictions/CSV/ZIP，不force；remote verified才算发布。22点只暂停10-1-20，不动其他任务、不自动延长次日。仅有价值结果、故障、需操作或22点交付通知，无变化安静结束。
'''
prompt = prefix + contract
(ROOT/'SUPERVISOR.txt').write_text(prompt, encoding='utf8')
automation = read(ROOT/'AUTOMATION_UPDATE.json'); automation['prompt'] = prompt
write(ROOT/'AUTOMATION_UPDATE.json', automation)
print(dict(phase=current['phase'], driver=driver, tests=24, training_started=True))

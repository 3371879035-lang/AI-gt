"""Refresh only the real owned graph phase and prior arithmetic audit."""
from datetime import datetime
from common import ROOT,read,write,sha,alive
phase=ROOT/'relation_origin_v34';driver=read(phase/'DRIVER.json')
complete=(phase/'REPORT.json').exists()
if not alive(driver['identity']) and not complete:raise ValueError('Unexpected owned driver exit; inspect identity/log')
live=read(phase/'LIVE.json') if (phase/'LIVE.json').exists() else {}
running=sum(alive(i) for i in live.get('running',{}).values())
results=list((phase/'results').glob('*/RESULT.json'));fails=list((phase/'results').glob('*/FAILED.json'))
session=read(phase/'SESSION.json');previous=ROOT/'arithmetic_origin_v33'
ar=read(previous/'AUDIT_DRIVER.json')
pending=dict(phase=previous.name,identity=ar['identity'],source_sha256=ar['source_sha256'],
    alive=alive(ar['identity']),completed=(previous/'AUDIT_COMPLETED.json').exists(),failed=(previous/'AUDIT_FAILED.json').exists(),
    root_interpreted=(previous/'ROOT_CURVE_INTERPRETATION.json').exists())
status='completed_pending_independent_audit' if complete else 'finite_driver_active_dynamic_training_queue'
current=dict(phase=phase.name,controller=str(phase/'controller.py'),status=status,
    driver_identity=driver['identity'],driver_alive=alive(driver['identity']),
    new_workers_training=running,queued_jobs=live.get('queued'),completed_jobs=len(results),failed_jobs=len(fails),
    source_sha256=session['sources']['relation_model.py'],session_sha256=sha(phase/'SESSION.json'),
    engineering_tests=read(phase/'TESTS.json'),actual_FIT_gate_sha256=sha(phase/'ACTUAL_PRE_FREEZE_GATE.json'),
    prior_root_reviewed_jobs=read(ROOT/'PHASES_REVIEWED.json')['total_actual_unique_jobs_reviewed'],
    prior_audits=[pending],scientific_promotion=False,new_submission_created=False,
    updated=datetime.now().astimezone().isoformat())
write(ROOT/'CURRENT_PHASE.json',current)
p=read(ROOT/'RELATION_GRAPH_ORIGIN_PROPOSAL.json')
p.update(status=status,source_written=True,independent_freeze_complete=True,driver_identity=driver['identity'],
    training_started=running>0 or len(results)>0,completed=complete,actual_official_score=None)
write(ROOT/'RELATION_GRAPH_ORIGIN_PROPOSAL.json',p)
tail=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf8').split('监督本对话',1)[1]
head=(f"最新阶段覆盖：relation_origin_v34独立freeze并启动finite controller driver{driver['identity']['pid']} created{driver['identity']['created']}，source{current['source_sha256']}。"
    f"最新{len(results)}完成、{len(fails)}失败、{running}本任务worker在执行；以实时snapshot为准，不冒半批完成。"
    '优先此绝对controller.py snapshot，核对自己的DRIVER创建时间/exe/cmdline/log，不重复启动。52工程checks（19新图＋33旧控制）及六actualFIT六机制配对均通过，仅工程证据。'
    'max10每worker1thread，CPU/RAM动态，不改在训snapshot、不停他人任务。\n\n'
    '新T2G借鉴机制：23token CLS+21numeric+category，2blocks32D/4heads，列head/tail归一化cosine sigmoid硬阈值+STE共享拓扑，样本q^Tdiag(r)k edge，跨层CLSreadout。'
    '禁止自环和CLS-key；empty outgoing采用最高合法cosine边无标签backoff。作者finite-10000learnedmask，closed mass和maxscore记录，不能声称无界score严格mask。'
    '6同allocation/init机制：mean/readout/frozen topology/learned fixedrelation/learned relation/PC；disabled不是等activecapacity。'
    'PC numeric-only2steps同.01aux；raw22 directdual NaNparent忽略；Time合法rowexcludedownFITOOF outputoffset/residual、oldIronexact。'
    '120wholeFIT MAE/AdamW.001固定，无externalweights/data/prior；owninner选已完成0/20/40/80/120再freeze blindouter。'
    '初39inner protectedmean/readout/fixed起点，ownfold Bayesian真实反馈排序6unseen学习分支，总57inner有限grammar，exhaustion不是learnedstop。'
    'PRE_METRIC_GATE完整blindhash、6actualV33Time/6V28direct fullcurves-events-pred-ID-step、6forest和actualT2必须exact先于truth。\n\n'
    '全部REPORT后仅一次launch_relation_audit_v34.py，检查无AUDIT_DRIVER/FAILED/COMPLETED；独立audit_relation_v34重建完整FIT-net/events与saved推理、source/data/hash/双metric。'
    'root亲读实际curve/pairedstrong/replay：FITinner间隙、topology/relation/readoutgradient、edgechanges/backoff/closedmass/floor/PCenergy，维护reviewed_jobs和registry。'
    '实现/审计错修复排除invalid，不当模型负结果；有效负结果换实质机制、不扫T2G层数/宽度/lr/seed/epoch。'
    'static/learned终点相同不宣称策略提升，有限语法/相关views/noise-floor未校准如实明示。\n\n'
    f"prior arithmetic_origin_v33正常完成45inner+41blind86、0trainingfail，driver14580不重启。当前完整audit{ar['identity']['pid']} created{ar['identity']['created']}：alive={pending['alive']} complete={pending['completed']} failed={pending['failed']}。"
    '仅核对自己AUDIT_DRIVER/log，禁止重复。root已读30新innercurve/全指标及30outer：winner对strong[-.0004616521005,0,-.00366058474675] mean-.00137407894909，弱T2+.00024415不是stronggain。'
    '等完整audit后root闭环并加86到registry，不能先称全部review；AM后期TimeFIT涨inner跌，directFIT也混合，不泛称仅overfit。'
    '当前没有新的官方96.53或新候选ZIP。所有已正常结束drivers/audits不恢复，main与其他对话完全保护。\n\n')
supervisor=head+'监督本对话'+tail
if (ROOT/'GRAPH_AUDIT_INTERRUPTION_RECOVERY.json').exists():
    recovery=read(ROOT/'GRAPH_AUDIT_INTERRUPTION_RECOVERY.json')
    extra=('本次进程中断恢复：旧graph driver32448及audit40032在无REPORT/FAILED/python traceback情况下结束，cause unknown，不声称OOM或其他AI原因。'
        f"核对全部记录的自己PID/创建时间/exe/cmdline均dead，保留{recovery['preserved_completed_jobs']}已完成RESULT及hash；"
        f"仅{len(recovery['interrupted_jobs'])}中断训练产物隔离保留再补跑，0已完成训练重复。新driver/audit通过native Windows Start-Process Hidden启动，"
        '不保证已查明根因。原source/config/seed/graph/reward未改，原日志/lock/partial保留；完整审计因未完成而恢复，不能称已审计86。'
        '见GRAPH_AUDIT_INTERRUPTION_RECOVERY.json；下一次须核对当前真实identity，不能使用历史PID自动重启。\n\n')
    supervisor=extra+supervisor
(ROOT/'SUPERVISOR.txt').write_text(supervisor,encoding='utf8')
auto=read(ROOT/'AUTOMATION_UPDATE.json');auto['prompt']=supervisor;write(ROOT/'AUTOMATION_UPDATE.json',auto)
publisher=ROOT/'publish.py';t=publisher.read_text(encoding='utf8')
t=t.replace("'arithmetic_attention_v33'):","'arithmetic_attention_v33','relation_graph_v34'):")
t=t.replace("'arithmetic_attention_v33') and","'arithmetic_attention_v33','relation_graph_v34') and")
t=t.replace("'arithmetic_origin_v33'):","'arithmetic_origin_v33','relation_origin_v34'):")
t=t.replace("AGG.update({'RELATION_GRAPH_ORIGIN_PROPOSAL.json','INNER_CHECKPOINT_REVIEW.json'})",
    "AGG.update({'RELATION_GRAPH_ORIGIN_PROPOSAL.json','INNER_CHECKPOINT_REVIEW.json','GRAPH_AUDIT_INTERRUPTION_RECOVERY.json'})")
publisher.write_text(t,encoding='utf8')
scout=read(ROOT/'GITHUB_METHOD_SCOUT_20261002.json')
for s in scout['authors_repositories']:
    if s['name']=='T2G-Former':s['actual_status']='Independent lawful shared-feature topology/readout V34:52 engineering checks+6 actual FIT paired gates; source frozen finite dynamic CPU execution. No proven strong-parent or official improvement.'
write(ROOT/'GITHUB_METHOD_SCOUT_20261002.json',scout)
print(dict(phase=phase.name,status=status,completed=len(results),failed=len(fails),running=running,
    queued=live.get('queued'),cpu=live.get('cpu_percent'),free_gb=live.get('free_gb'),prior_audit=pending))

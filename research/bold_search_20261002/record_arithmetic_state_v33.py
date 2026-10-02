"""Refresh real finite arithmetic phase and prior audit; preserve other tasks."""
from datetime import datetime
from common import ROOT,read,write,sha,alive
phase=ROOT/'arithmetic_origin_v33';driver=read(phase/'DRIVER.json');completed=(phase/'REPORT.json').exists()
if not alive(driver['identity']) and not completed:raise ValueError('Unexpected own driver exit; diagnose recorded identity/log')
live=read(phase/'LIVE.json') if (phase/'LIVE.json').exists() else {}
running=sum(alive(i) for i in live.get('running',{}).values());results=list((phase/'results').glob('*/RESULT.json'))
fails=list((phase/'results').glob('*/FAILED.json'));session=read(phase/'SESSION.json')
status='completed_pending_independent_audit' if completed else 'finite_driver_active_dynamic_training_queue'
feedback=read(phase/'FEEDBACK_REVIEW.json') if (phase/'FEEDBACK_REVIEW.json').exists() else {}
if (phase/'AUDIT_COMPLETED.json').exists():status='completed_independent_audit_pending_root_interpretation'
if feedback.get('status')=='complete_root_interpreted_no_promotion':status='completed_root_reviewed_no_promotion'
previous=ROOT/'column_origin_v32';audit=read(previous/'AUDIT_DRIVER.json')
pending=dict(phase='column_origin_v32',identity=audit['identity'],source_sha256=audit['source_sha256'],
    alive=alive(audit['identity']),completed=(previous/'AUDIT_COMPLETED.json').exists(),failed=(previous/'AUDIT_FAILED.json').exists())
current=dict(phase='arithmetic_origin_v33',controller=str(phase/'controller.py'),status=status,
    driver_identity=driver['identity'],driver_alive=alive(driver['identity']),new_workers_training=running,
    queued_jobs=live.get('queued'),completed_jobs=len(results),failed_jobs=len(fails),
    source_sha256=session['sources']['arithmetic_model.py'],session_sha256=sha(phase/'SESSION.json'),
    engineering_tests=read(phase/'TESTS.json'),actual_FIT_gate_sha256=sha(phase/'ACTUAL_PRE_FREEZE_GATE.json'),
    prior_root_reviewed_jobs=read(ROOT/'PHASES_REVIEWED.json')['total_actual_unique_jobs_reviewed'],
    prior_audits=[pending],scientific_promotion=False,new_submission_created=False,
    updated=datetime.now().astimezone().isoformat())
write(ROOT/'CURRENT_PHASE.json',current)
p=read(ROOT/'ARITHMETIC_INTERACTION_ORIGIN_PROPOSAL.json');p.update(status=status,
    source_written=True,engineering_checks_complete=True,independent_freeze_complete=True,
    driver_identity=driver['identity'],training_started=running>0 or len(results)>0,completed=completed,
    source_sha256=current['source_sha256'],actual_official_score=None)
write(ROOT/'ARITHMETIC_INTERACTION_ORIGIN_PROPOSAL.json',p)
scout=read(ROOT/'GITHUB_METHOD_SCOUT_20261002.json')
for r in scout['authors_repositories']:
    if r['name']=='TabICL':r['actual_status']='Independent small V32 completed45inner+41blind0failure; paired inner-only winner mean-0.00142120424 vs actual strong local parent. Complete FIT rebuild audit pending; no promotion/new ZIP.'
    if r['name']=='AMFormer':r['actual_status']='Independent per-row sparse arithmetic/learned prompt/PC source implemented,33 checks+6 actual FIT paired gates; frozen finite CPU driver launched. No official improvement established.'
write(ROOT/'GITHUB_METHOD_SCOUT_20261002.json',scout)
tail=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf8').split('监督本对话',1)[1]
head=(f"最新阶段覆盖：arithmetic_origin_v33独立freeze并启动finite controller driver{driver['identity']['pid']} created{driver['identity']['created']}，source{current['source_sha256']}。"
    f"最新{len(results)}完成、{len(fails)}失败、{running}本任务worker在执行；实时snapshot为准，不将半批冒完成。"
    '优先此绝对controller.py snapshot，仅核对自己DRIVER身份/log/RESULT/FAILED，正常完成绝不重启。33工程检查＋六actualFIT五机制配对已通过，不是得分证明。CPU/RAM逐job动态调度，max10单thread，不能抢停别人任务或改在训snapshot。\n\n'
    '新表示借鉴AMFormer primary4.1eq2-4/4.2及作者MemoryBlock279-394：21distinct affine numerical32D＋category，2blocks，每block双stream4head top3，two-additive对additive＋log1pReLU/exp。'
    '显式采用作者+1而非论文epsilon；paper masked-softmax聚合替代作者groupedconv。重要adaptation去掉作者global batch min/max，固定elementwise logaggregate bound[-12,12]，记录saturation与querygroup容差。'
    'learned22 sharedprompts与samplequeries配对；same-allocation/init/fullFITbudget，lastheadzero所以初始TimeexactT2但不声称hiddenfunctions相同。'
    'numeric-onlyPC2steps，同.01aux；raw22独立dual不读NaNparent，Time仅合法rowexcludedFITOOF outputoffset/targetresidual，oldIronexact。FIT统计/类别初始化，不读querytruth，无externaldata/weights/syntheticprior。'
    '120wholeFIT original-unitMAE/mean AdamW.001固定，不扫width/depth/topk/lr/seed/epoch。五mechanisms×2origins，controls actualT2/forest/V28。初33inner后ownfoldBayesian实测反馈排序四unseen promptproduct/PC origins，共最多45inner；grammar exhaustion不是learnedstop。'
    'owninner完成checkpoint选0/20/40/80/120再freeze，然后blindouter；PRE_METRIC_GATE所有blindhash/actualoldV28全curves-events/森林/T2先于metrictruth。禁止fullteacher冒foldteacher、outer/official/原689进入reward。\n\n'
    'v33全部REPORT之后仅一次launch_arithmetic_audit_v33.py，要求无AUDIT_DRIVER/FAILED/COMPLETED；audit_arithmetic_v33独立source/data/model/pred/fullFITnet/curve/events/saved双metric重建。'
    'root亲自读所有newRESULT、实际完整或代表curve：FIT/inner间隙、numeric/secondstream/promptgradient、routinghash、saturation/floor/PCenergy与actual同fold父子/replay。maintain reviewed_jobs/registry和有证据proposal。'
    '审计错修复排除invalid证据，不当模型失败；有效负结果换实质表示/监督/结构，不扫当前amprompt参数；在训无新结果不是失败，不循环等。\n\n'
    f"并行prior audit：column_origin_v32已完成45inner+41blind0fail，driver34540正常结束不重启；完整audit31684 created{audit['identity']['created']}已启动。"
    '优先核对其AUDIT_DRIVER/log/AUDIT_COMPLETED/FAILED真实状态，不重复启动。当前root已读全部30新inner完整curve摘要与outer全部Time角色：winner对strong三fold+.00197195/0/-.00623556，mean-.00142120424；对弱T2+.000197不是强父收益。'
    'induced-column direct比row-only有弱控收益但FIT/inner仍远弱，不能把全部失败称仅overfit。column/inducing/QASSMaxgradients和PCenergy确有变化，newfloor0。'
    '原32源码320steps/wholeFITmemory/whole64chunk exclusion固定，不能按outer事后换role/mix。'
    '完整audit全部hash/FITtrajectory/net/memory/stat重建完成后root再亲读paired/outer/replay并加86到registry，之前不能称全部rootreview。若FAILED先读实现/协议traceback，不恢复已完成driver。\n\n'
    'prior1573actualuniquejobs已rootreview，含controls/refits不是1573算法；V29/V30/V31均无可推广强父收益。V31所有12Time0，winnerstrong0继承旧父。'
    '旧normalfinite drivers/audits不恢复，V29原退出cause未知且22completed未重训仅补19missing。static/learnedterminal相同不宣传policyuplift。'
    '没有新的官方96.53或比赛ZIP，GitHub仅source和aggregates，main及他人任务保护。\n\n')
supervisor=head+'监督本对话'+tail
(ROOT/'SUPERVISOR.txt').write_text(supervisor,encoding='utf8')
auto=read(ROOT/'AUTOMATION_UPDATE.json');auto['prompt']=supervisor;write(ROOT/'AUTOMATION_UPDATE.json',auto)
print(dict(phase=current['phase'],status=status,completed_jobs=len(results),failed_jobs=len(fails),
    driver_alive=current['driver_alive'],running_workers=running,queued=live.get('queued'),
    cpu_percent=live.get('cpu_percent'),free_gb=live.get('free_gb'),prior_audit=pending))

"""Record only the current finite task's real state; refresh bounded supervision."""
from datetime import datetime
from common import ROOT,read,write,sha,alive
phase=ROOT/'column_origin_v32';driver=read(phase/'DRIVER.json')
completed=(phase/'REPORT.json').exists();audit_done=(phase/'AUDIT_COMPLETED.json').exists()
if not alive(driver['identity']) and not completed:
    raise ValueError('Unexpected driver exit; inspect only own recorded identity/log')
live=read(phase/'LIVE.json') if (phase/'LIVE.json').exists() else {}
running=sum(alive(ident) for ident in live.get('running',{}).values())
session=read(phase/'SESSION.json');source_hash=session['sources']['column_model.py']
results=list((phase/'results').glob('*/RESULT.json'));fails=list((phase/'results').glob('*/FAILED.json'))
status='completed_pending_independent_audit' if completed else 'finite_driver_active_dynamic_training_queue'
if audit_done:status='completed_independent_audit_pending_root_interpretation'
feedback=read(phase/'FEEDBACK_REVIEW.json') if (phase/'FEEDBACK_REVIEW.json').exists() else {}
if feedback.get('status')=='complete_root_interpreted_no_promotion':status='completed_root_reviewed_no_promotion'
current=dict(phase='column_origin_v32',controller=str(phase/'controller.py'),status=status,
    driver_identity=driver['identity'],driver_alive=alive(driver['identity']),new_workers_training=running,
    queued_jobs=live.get('queued'),completed_jobs=len(results),failed_jobs=len(fails),
    source_sha256=source_hash,session_sha256=sha(phase/'SESSION.json'),
    engineering_tests=read(phase/'TESTS.json'),actual_FIT_gate_sha256=sha(phase/'ACTUAL_PRE_FREEZE_GATE.json'),
    prior_root_reviewed_jobs=read(ROOT/'PHASES_REVIEWED.json')['total_actual_unique_jobs_reviewed'],
    scientific_promotion=False,new_submission_created=False,updated=datetime.now().astimezone().isoformat())
write(ROOT/'CURRENT_PHASE.json',current)
p=read(ROOT/'COLUMN_COMPRESSION_ORIGIN_PROPOSAL.json')
p.update(status=status,driver_identity=driver['identity'],training_started=len(results)>0 or running>0,
    completed=completed,source_sha256=source_hash,official_score_predicted=None)
write(ROOT/'COLUMN_COMPRESSION_ORIGIN_PROPOSAL.json',p)
prior=read(ROOT/'GRADIENT_HARD_TREE_ORIGIN_PROPOSAL.json')
prior.update(status='completed_root_reviewed_no_promotion',completed=True,
    independent_audit_complete=True,scientific_promotion=False,new_submission_created=False)
write(ROOT/'GRADIENT_HARD_TREE_ORIGIN_PROPOSAL.json',prior)
scout=read(ROOT/'GITHUB_METHOD_SCOUT_20261002.json')
for r in scout['authors_repositories']:
    if r['name']=='GRANDE':
        r['actual_status']='V31 completed39inner+35blind; complete FIT trajectories rebuilt exactly and root-reviewed; no strong-parent gain or new submission.'
    if r['name'] in ('NanoTabICL','TabICLv2','TabICL'):
        r['actual_status']='V32 small independent column-compression/ICL/QASSMax/PC adaptation,30 checks+6 actual FIT paired gates, frozen finite CPU driver; no external weights/data/prior training, no official gain established.'
write(ROOT/'GITHUB_METHOD_SCOUT_20261002.json',scout)
tail=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf8').split('监督本对话',1)[1]
head=(f"最新阶段覆盖：column_origin_v32已独立freeze并启动finite controller driver{driver['identity']['pid']} created{driver['identity']['created']}，source{source_hash}。"
    f"最新记录{len(results)}完成、{len(fails)}失败、{running}本任务worker在训；以实时snapshot为准，不将半批称完成。"
    '优先此绝对controller.py snapshot，核对本任务DRIVER身份/log/RESULT/FAILED，正常完成绝不重启。CPU/RAM逐job动态调度，只有driver而无worker可为等资源，不假称NN在训。30工程检查和六actualFIT五机制配对已通过；这不是得分证明。\n\n'
    '新有限Transformer借鉴作者TabICLv2/NanoTabICL：target-aware induced column sets→2CLS rowcompression→separate support/query ICL，length scaling与query-adaptive QASSMax，numeric token PC同aux预算。'
    'overlapping groups每continuous读取(i,i+1,i+3)，类别单独；8inducing/2columns/2row/2ICL是固定小实现，不扫层数宽度。support带FIT标签，query无标签且不能更新support/column latent；QASSMax初始base1/gate0是配对adaptation。'
    '320 FIT-only updates，32episode queries与至多96 disjoint supports，两固定合法FIT panels推理。Time合法rowexcluded OOF仅output offset、oldIronexact；independent direct raw22忽略NaN parent。'
    'FIT-normalization/baseline是ordinary supervisedFIT，不宣称端到端episodehonesty或广泛foundation pretraining。whole64-row诊断chunk从support排除，privateFIT memory不得公开。querygroup float32容差声明，不冒逐位group不变。'
    '初始33inner含实际T2/森林/V28控制，随后ownfold Bayesian依据实际inner反馈排序四个未见query-scaling/PC arms，四wave最多45inner。finite grammar exhaustion不是learnedstop。'
    '全部inner完成后freeze graph/config/epoch再label-blind refit，PRE_METRIC_GATE全部blind hash/6actualV28 fullcurves-events/6森林/T2先于metrictruth。不使用outer、official或原689作reward，不部署全量teacher充折内teacher。\n\n'
    'REPORT完整后仅一次launch_column_audit_v32.py，要求无AUDIT_DRIVER/FAILED/COMPLETED；核对所记录audit创建时间/exe/cmdline/log。'
    'audit_column_v32.py检查全部source/data/model/pred/curves/stages/saved metrics，独立重建全部neural FIT trajectory/net tensors/memory/statistics exact。完成后root亲读新增全部RESULT和完整或代表curve：FIT/inner间隙、column/inducing/label/scaling梯度、PC energy、same-init/actualepisode预算、pairedstrong及真实replay。'
    '维护reviewed_jobs/PHASES_REVIEWED与实测causal proposal。审计错误修复排除invalid证据，不当模型失败；在训无结果不判失败。不恢复正常结束旧driver或重复audit，不循环等。\n\n'
    'V31已完成39inner+35blind、0fail，完整独立FIT/net/reference重建/root解释完成，所有12Time inner选0；winner对strong0全继承历史。'
    'direct路由比同init fixed有弱控收益，但仍弱于actual T2/森林/V28；FIT与inner都弱，不能把所有失败说成仅过拟合。禁止扫hard treecount/depth/lr/seed/steps，未出新ZIP。'
    'V29/V30也全root审核，prior累计1573actualuniquejobs含controls/refits不是1573算法。static/learned terminal相同不宣传policy提升。V30单外层role正向只诊断，禁止outer事后选role/mix。'
    'V31 driver44676/audit43112、V29/V30各finite driver/audit正常完成不重启；V29原4608退出cause未知，22完成未重训，仅补19缺失。\n\n')
supervisor=head+'监督本对话'+tail
(ROOT/'SUPERVISOR.txt').write_text(supervisor,encoding='utf8')
auto=read(ROOT/'AUTOMATION_UPDATE.json');auto['prompt']=supervisor;write(ROOT/'AUTOMATION_UPDATE.json',auto)
print(dict(phase=current['phase'],status=status,driver_alive=current['driver_alive'],
    completed_jobs=len(results),failed_jobs=len(fails),running_workers=running,queued=live.get('queued'),
    cpu_percent=live.get('cpu_percent'),free_gb=live.get('free_gb'),
    root_reviewed=current['prior_root_reviewed_jobs'],new_candidate=False))

"""Record actual finite matrix-gradient execution without polling loops."""
from datetime import datetime
from common import ROOT,read,write,sha,alive
p=ROOT/'kronecker_origin_v42';s=read(p/'SESSION.json');d=read(p/'DRIVER.json')['identity']
live=read(p/'LIVE.json') if (p/'LIVE.json').exists() else {};complete=(p/'REPORT.json').exists()
current=dict(phase=p.name,status='finite_completed_pending_independent_audit' if complete else 'finite_execution_active',
    driver_identity=d,driver_alive=alive(d),source_sha256=s['sources']['gradient_model.py'],
    inner_completed=len(list((p/'results').glob('inner_*/RESULT.json'))),
    blind_completed=len(list((p/'results').glob('outer_*/RESULT.json'))),
    failures=len(list((p/'results').glob('*/FAILED.json'))),root_reviewed_unique_jobs=2433,
    audit_completed=(p/'AUDIT_COMPLETED.json').exists(),audit_failed=(p/'AUDIT_FAILED.json').exists(),
    running_own_workers=len(live.get('running',{})),queued_jobs=live.get('queued'),
    latest_proposal='KRONECKER_GRADIENT_ORIGIN_PROPOSAL.json',checked_at=datetime.now().astimezone().isoformat(),no_new_submission=True)
if (p/'AUDIT_DRIVER.json').exists():
    a=read(p/'AUDIT_DRIVER.json');current['audit_identity']=a['identity'];current['audit_alive']=alive(a['identity'])
write(ROOT/'CURRENT_PHASE.json',current)
proposal=read(ROOT/'KRONECKER_GRADIENT_ORIGIN_PROPOSAL.json')
proposal.update(status='full_model_independently_frozen_finite_execution',phase=p.name,full_model_implemented=True,
    actual_FIT_training_started=True,independently_frozen=True,source_sha256=s['sources']['gradient_model.py'],
    driver_identity=d,model_unittest_methods=10,numerical_checks_included=8,
    actual_FIT_two_epoch_update_pairs=9,actual_V41_short_full_trajectories=3,
    finite_inner_budget=30,scientific_promotion=False,new_submission_created=False)
proposal['homology']['actual_source_rechecked']=True
write(ROOT/'KRONECKER_GRADIENT_ORIGIN_PROPOSAL.json',proposal)
prefix=(f'最新阶段覆盖：kronecker_origin_v42已独立freeze并native Hidden启动finite driver{d["pid"]} created{d["created"]}，'
    f'source{s["sources"]["gradient_model.py"]}。本次实时记录{current["inner_completed"]}inner/{current["blind_completed"]}blind、'
    f'{current["failures"]}失败，{current["running_own_workers"]}本任务worker，queued{current["queued_jobs"]}；优先本phase绝对controller.py snapshot，'
    '核对自己DRIVER真实identity/log，以实时文件为准；不冒半批完成，正常finite完成不重启，资源门控排队不称NN在训。'
    '10unittest methods（含8数值primitives）、9actualFIT两epoch update配对和3actualV41 fullhidden AdamW短完整curve/events exact通过，仅工程证据。\n\n'
    '新训练几何为same-FIT unrestricted existing-hidden delta的diagonal AdaGrad/matrix inversefourthroot/按同field diagonalnorm graft配对；'
    'L+=GG.T、R+=G.TG、D+=G²，matrixeps1e-12、diageps1e-8、eta.0003/16epochs固定，无momentum/EMA/额外decay；'
    '分field2D float64 spectral roots，不是exact Hessian/Fisher/非凸收敛保证，禁止damping/eta/seed/epoch扫参。'
    '原W0/input/bias/head/coordinate/logcenter/reference/statistics冻结，完整七网络Productround10/MDV2/oldIron保留。'
    '同parameterclass/init/batch exposure，actualV41 fullDelta AdamW完整历史与18actualV12普通inner/outer必需。'
    '初24inner保护strong/ordinary/fullhidden/diagonal，两轮ownfold真实Bayesian反馈排序未见matrix/grafted分支，总30inner。'
    '有限grammar exhaustion不是learnedstop，terminal同不宣传policy收益。owninner0/2/4/8/12/16完成点选择，'
    '参数和metricstate一起restore再freeze blindouter，query从不更新preconditioner。'
    'FIT父in-sample ownFIT非OOF，森林actualrowexcluded，无externalweights/data/querytruth/official/original689进入训练reward。\n\n'
    'REPORT后仅一次native Hidden启动audit_kronecker_gradient_v42.py，先确认无AUDIT_DRIVER/COMPLETED/FAILED；'
    'audit自己main工作前写真实identity/source。审计全部artifact/source/data/hash/保存推理/双metric、selected参数/metric counters/全部冻结original，'
    '仅AUDIT_PLAN训练前固定9new inner完整FIT曲线/events/tensors/online moments/pred重建，不冒所有NN重训。'
    'root亲读全30inner、9new完整curve/所有9newouter双metric/实际strong父子/replay，完成前不加registry。'
    'PRE_METRIC_GATE全部blindhash、6actualV41 fullhidden inner/outer fullcurves/events、18V12与森林/T2先truth；'
    '有效负结果换实质机制，不调失败preconditioner参数；实现错修复排除invalid，不当模型负结果。\n\n'
    '此前V41已50audit/root闭环，总2433actualuniquejob含controls/refits不是2433算法；全部nonzero newouter负strong，'
    'winner0继承旧父，不推广不出ZIP。rank2和fullhidden确实运动不是inactive；不重跑完成drivers/audits。'
    '22点验收不变，目前无新official96.53或合格新ZIP。\n\n')
old=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf8');marker='监督本对话 D:\\AI+钢铁 的10月2日研究';i=old.rfind(marker)
if i<0:raise ValueError('Stable rules absent')
text=prefix+old[i:];(ROOT/'SUPERVISOR.txt').write_text(text,encoding='utf8')
a=read(ROOT/'AUTOMATION_UPDATE.json');a['prompt']=text;write(ROOT/'AUTOMATION_UPDATE.json',a)
publisher=ROOT/'publish.py';t=publisher.read_text(encoding='utf8')
t=t.replace("'factor_adaptation_v41'):","'factor_adaptation_v41','kronecker_gradient_v42'):").replace("'factor_adaptation_v41') and","'factor_adaptation_v41','kronecker_gradient_v42') and")
t=t.replace("'factor_origin_v41'):","'factor_origin_v41','kronecker_origin_v42'):")
publisher.write_text(t,encoding='utf8');compile(t,str(publisher),'exec')
print(current)

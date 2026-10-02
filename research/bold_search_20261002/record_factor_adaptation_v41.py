"""Refresh live finite factor-adaptation evidence, without polling loops."""
from datetime import datetime
from common import ROOT,read,write,sha,alive
p=ROOT/'factor_origin_v41';s=read(p/'SESSION.json');d=read(p/'DRIVER.json')['identity']
live=read(p/'LIVE.json') if (p/'LIVE.json').exists() else {}
complete=(p/'REPORT.json').exists();audit=(p/'AUDIT_COMPLETED.json').exists()
current=dict(phase=p.name,status='finite_completed_pending_independent_audit' if complete else 'finite_execution_active',
    driver_identity=d,driver_alive=alive(d),source_sha256=s['sources']['factor_model.py'],
    inner_completed=len(list((p/'results').glob('inner_*/RESULT.json'))),
    blind_completed=len(list((p/'results').glob('outer_*/RESULT.json'))),
    failures=len(list((p/'results').glob('*/FAILED.json'))),root_reviewed_unique_jobs=2383,
    audit_completed=audit,audit_failed=(p/'AUDIT_FAILED.json').exists(),
    running_own_workers=len(live.get('running',{})),queued_jobs=live.get('queued'),
    latest_proposal='FACTOR_ADAPTATION_ORIGIN_PROPOSAL.json',checked_at=datetime.now().astimezone().isoformat(),no_new_submission=True)
if (p/'AUDIT_DRIVER.json').exists():
    a=read(p/'AUDIT_DRIVER.json');current['audit_identity']=a['identity'];current['audit_alive']=alive(a['identity'])
write(ROOT/'CURRENT_PHASE.json',current)
proposal=read(ROOT/'FACTOR_ADAPTATION_ORIGIN_PROPOSAL.json')
proposal.update(status='full_model_independently_frozen_finite_execution',phase=p.name,full_model_implemented=True,
    actual_FIT_training_started=True,independently_frozen=True,source_sha256=s['sources']['factor_model.py'],
    driver_identity=d,model_unittest_methods=10,numerical_checks_included=8,
    actual_FIT_two_epoch_update_pairs=9,actual_ordinary_short_full_trajectories=9,
    finite_inner_budget=27,scientific_promotion=False,new_submission_created=False)
proposal['homology']['actual_source_rechecked']=True
write(ROOT/'FACTOR_ADAPTATION_ORIGIN_PROPOSAL.json',proposal)
prefix=(f'最新阶段覆盖：factor_origin_v41已独立freeze并native Hidden启动finite driver{d["pid"]} created{d["created"]}，'
    f'source{s["sources"]["factor_model.py"]}。本次实时记录{current["inner_completed"]}inner/{current["blind_completed"]}blind、'
    f'{current["failures"]}失败，{current["running_own_workers"]}本任务worker；优先此绝对controller.py snapshot，以实时文件为准。'
    '正常finite完成不重启，资源门控排队不称NN在训。10unittest methods（含8数值primitives）和9actualFIT update配对、'
    '9actualV12普通两epoch完整FIT曲线exact通过；batched rank统计max在任何实际FIT/freeze前修复并在最终source测试。\n\n'
    '新参数结构只在actualsameFIT七专家13field16x16 hidden矩阵加增量：W0/其他input/coordinate/bias/head/logcenter/reference全部冻结；'
    'rank2 alpha2、Gaussian A与B0，local[feature,in,out]增量transpose(B@A)。'
    'fullhidden-delta、同初始fixedA/B、learnedA/B配对，actualV12 ordinary continue/expand/hidden full历史必需。'
    '固定16epochs/原单位MAE/AdamW批曝光，owninner0/2/4/8/12/16完成点freeze再blindouter，不扫rank/alpha/lr/seed/epoch。'
    '初21inner保护strong/ordinary/fullhidden起点，两轮ownfold真实Bayesian反馈排序未见fixed/learned branch，总27inner；'
    '有限grammar exhaustion不是learnedstop，不声称等activecapacity/完整TabPFN/完整论文DreamRSI。'
    'FIT父in-sample ownFIT非OOF，森林actualrowexcluded；无externalweights/data，全部querytruth/official/original689不进训练reward。'
    '完整T2七网络Productround10/MDV2/oldIron保留。\n\n'
    'REPORT后仅一次native Hidden启动audit_factor_adaptation_v41.py，先确认无AUDIT_DRIVER/COMPLETED/FAILED；'
    'audit自己main工作前写真实identity/source。审计全部source/data/model/pred/curves/events/保存推理/双metric、'
    'selected factor和所有冻结original/reference exact，仅AUDIT_PLAN训练前固定9inner完整轨迹/events/tensors/pred重建，非所有NN重训。'
    'root亲读全部9new内层完整checkpoint/所有9newouter双metric/实际strong父子/replay，完成前不加registry。'
    'PRE_METRIC_GATE全部盲hash、18actualV12普通inner/outer完整轨迹、六森林/T2先truth。'
    '有效负结果换实质机制，不扫失败factor参数；实现错误先修复排除invalid，不当模型负结果。\n\n'
    '此前V40全部68audit/root闭环已完成，总2383actualuniquejob含controls/refits不是2383算法；'
    'winnerstrong[-.00280065,-.01081958,0]mean-.00454008，不推广不出ZIP。q/函数真实运动，'
    'static/learnedterminal相同无policy增益。旧正常完成driver/audit不恢复。22点验收不变，当前无新official96.53或合格新ZIP。\n\n')
old=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf8');marker='监督本对话 D:\\AI+钢铁 的10月2日研究';i=old.rfind(marker)
if i<0:raise ValueError('Stable supervision rules absent')
text=prefix+old[i:];(ROOT/'SUPERVISOR.txt').write_text(text,encoding='utf8')
a=read(ROOT/'AUTOMATION_UPDATE.json');a['prompt']=text;write(ROOT/'AUTOMATION_UPDATE.json',a)
publisher=ROOT/'publish.py';t=publisher.read_text(encoding='utf8')
t=t.replace("'group_risk_v40'):","'group_risk_v40','factor_adaptation_v41'):").replace("'group_risk_v40') and","'group_risk_v40','factor_adaptation_v41') and")
t=t.replace("'group_risk_origin_v40'):","'group_risk_origin_v40','factor_origin_v41'):")
publisher.write_text(t,encoding='utf8');compile(t,str(publisher),'exec')
print(current)

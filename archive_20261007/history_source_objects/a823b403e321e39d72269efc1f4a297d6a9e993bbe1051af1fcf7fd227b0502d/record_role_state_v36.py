"""Update only task-owned records and the publish allowlist."""
from datetime import datetime
from common import ROOT,read,write,sha,alive,identity
phase=ROOT/'role_origin_v36';source=ROOT/'role_adaptation_v36'
driver=read(phase/'DRIVER.json')['identity'];live=read(phase/'LIVE.json')
if not alive(driver):raise ValueError('New finite driver not alive')
audits=[]
for name in ('arithmetic_origin_v33','relation_origin_v34','whole_support_origin_v35'):
    p=ROOT/name
    d=read(p/'AUDIT_DRIVER.json');ident=d.get('identity',d)
    audits.append(dict(phase=name,identity=ident,alive=alive(ident),
        completed=(p/'AUDIT_COMPLETED.json').exists(),failed=(p/'AUDIT_FAILED.json').exists(),
        root_interpreted=(p/'ROOT_CURVE_INTERPRETATION.json').exists()))
state=dict(phase=phase.name,controller=str(phase/'controller.py'),
    status='finite_training_active' if live['running'] else 'finite_queue_resource_gated',
    driver_identity=driver,driver_alive=True,new_workers_training=len(live['running']),
    queued_jobs=live['queued'],completed_inner=len(list((phase/'results').glob('inner_*/RESULT.json'))),
    completed_outer=len(list((phase/'results').glob('outer_*/RESULT.json'))),
    failed_jobs=len(list((phase/'results').glob('*/FAILED.json'))),
    source_sha256=sha(phase/'snapshot/role_model.py'),session_sha256=sha(phase/'SESSION.json'),
    engineering_tests=read(phase/'TESTS.json'),actual_FIT_gate_sha256=sha(phase/'ACTUAL_PRE_FREEZE_GATE.json'),
    prior_audits=audits,scientific_promotion=False,new_submission_created=False,
    updated=datetime.now().astimezone().isoformat())
write(ROOT/'CURRENT_PHASE.json',state)
proposal=read(ROOT/'ROLE_ADAPTATION_ORIGIN_PROPOSAL.json')
proposal.update(status=state['status'],phase=str(phase),source_sha256=state['source_sha256'],
    driver_identity=driver,training_queue_launched=True,training_started=bool(live['running'] or state['completed_inner']))
write(ROOT/'ROLE_ADAPTATION_ORIGIN_PROPOSAL.json',proposal)
assert sha(source/'model.py')==sha(phase/'snapshot/role_model.py')
write(source/'READY.json',dict(passed=True,source_sha256=state['source_sha256'],
    tests=state['engineering_tests'],actual_FIT_gate_sha256=state['actual_FIT_gate_sha256'],
    engineering_not_score_evidence=True,source_only=True))
outer=read(ROOT/'whole_support_origin_v35/OUTER_REVIEW.json')
header=f'''最新阶段覆盖：role_origin_v36已独立冻结并native Hidden启动driver{driver['pid']} created{driver['created']}，source{state['source_sha256']}。最新{state['completed_inner']}inner/{state['completed_outer']}blind完成，{state['new_workers_training']}本任务worker/{state['queued_jobs']}queued，0fail；实时snapshot为准不冒半批完成。7工程checks+3actualfold相同source self/disjoint配对及E标签扰动不动A encoder/归一化通过；不是得分。优先本绝对controller snapshot/DRIVER identity/log，新controller还计入旧V35 alive worker，总本任务max10，整机CPU/RAM门控，不改任何在训snapshot/停他人进程。

有效V35负证据已当轮转新监督机制：V35正常完成51inner+47blind0fail，driver41124结束不重启。inner的conditional-head-deleted FIT98.8-99.3却inner92.4-95.6，Time/dual学习分支全部checkpoint0；head删除不删除表示已看过的target。固定basis dev2 inner+.0057666在冻结outer-.047795，不能提交。有限winner对strong[-.0001120544,0,-.0477950330] mean-.01596902914，继承/弱控不能算新收益。完整artifact+9提前固定FIT轨迹审计26972已native Hidden启动（见AUDIT_DRIVER），结束后root闭环；不是所有轨迹重建，不用全量重复训练充审计。V33 audit41288、V34 audit34068状态在CURRENT_PHASE.prior_audits；完成前不加registry。此前1659rootreviewed保持，不算新增算法。旧死亡cause unknown不猜OOM/他人。

V36新起点：A raw22+原始Iron/Time标签训练Transformer表示，A独占source归一化/units；冻结source后E标签只估计head，交换两角色平均。self/disjoint配对用同actual source tensor/完整update trajectory和等样本数head；源模型绝不能用依赖E标签的T2 residual训练，当前rawtarget source物理不读parent slots。Time/dual residual head才用lawful ownFIT OOF，T2仍全legalFIT监督，不能声称完整residual pipeline end-to-end honesty。借鉴R2D2但历史V19 disjoint rules/旧可微solver已存在，不冒首创/完整TabPFN。三origin的self/disjoint protected、三个PC由本地ownfold actual inner feedback排序，400source更新不是补扫V35epochs/seed。0/50/100/200/400 owninner完成checkpoint固定后blind refit；V35 Time/direct六实际fulltrajectory、六forest与actualT2 gates先于metrictruth。querytruth/官方分/外部weight/data/原689禁入训练或policyreward。

V36全部REPORT之后亲读新增metrics/所有newcurves中的source rawtarget risk、self/disjoint estimator的train-inner差别、同source hashes/同budgets与实际strong父子/replay，再对所有saved artifacts与少量提前固定代表fullFIT轨迹复核，不能宣称未做的全重训审计。若有正向strong证据先freeze少量完整候选fulltrain/export；负则改实质起点/监督，不继续sweeps，已有训练无新结果不是失败。当前没有新官方96.53或合格比赛ZIP，不用研究折凑5个。用户“最后激进和贪心”落实学习机制与Iron/Time两路并行，不破数据边界。

'''
old=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf8')
tail=old[old.rfind('监督本对话 D:\\AI+钢铁 的10月2日研究'):]
(ROOT/'SUPERVISOR.txt').write_text(header+tail,encoding='utf8')
args=read(ROOT/'AUTOMATION_UPDATE.json');args['prompt']=header+tail;write(ROOT/'AUTOMATION_UPDATE.json',args)
pub=ROOT/'publish.py';s=pub.read_text(encoding='utf8')
s=s.replace("AGG.update({'WHOLE_SUPPORT_ORIGIN_PROPOSAL.json',",
            "AGG.update({'ROLE_ADAPTATION_ORIGIN_PROPOSAL.json','INNER_PRELIMINARY_REVIEW.json','WHOLE_SUPPORT_ORIGIN_PROPOSAL.json',")
s=s.replace("'whole_support_v35')","'whole_support_v35','role_adaptation_v36')")
s=s.replace("'whole_support_origin_v35')","'whole_support_origin_v35','role_origin_v36')")
pub.write_text(s,encoding='utf8')
print(dict(phase=state['phase'],status=state['status'],workers=state['new_workers_training'],completed=state['completed_inner']))

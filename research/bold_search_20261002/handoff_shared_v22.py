"""Bind real immutable shared-field training, not a queued proposal."""
from datetime import datetime,timezone,timedelta
from common import ROOT,read,write,sha,alive
phase=ROOT/'shared_origin_v22';s=read(phase/'SESSION.json');tests=read(phase/'TESTS.json');gate=read(phase/'ACTUAL_PRE_FREEZE_GATE.json')
driver=read(phase/'DRIVER.json')['identity']
if not tests['passed'] or tests['tests']!=78 or not gate['passed'] or gate['source_sha256']!=s['sources']['field_model.py']:raise ValueError('Independent gate')
now=datetime.now(timezone(timedelta(hours=8))).isoformat();proposal=ROOT/'SHARED_SPLIT_ORIGIN_PROPOSAL.json';c=read(ROOT/'CURRENT_PHASE.json')
c.update(phase=phase.name,controller=str(phase/'controller.py'),driver=driver,status='independently_frozen_shared_field_training_started',updated=now,
    previous_actual_jobs_completed_and_reviewed=899,actual_counts_at_handoff=None,engineering_tests=tests,engineering_tests_passed=78,
    frozen_session_sha256=sha(phase/'SESSION.json'),session_sha256=sha(phase/'SESSION.json'),model_source_sha256=s['sources']['field_model.py'],driver_normal_ended=False,
    next_origin_real_training_started=True,next_independent_origin_proposal=str(proposal),next_cause_proposal=str(proposal),
    previous_review=str(ROOT/'soft_origin_v21/FEEDBACK_REVIEW.json'),scientific_promotion=False,new_submission_created=False)
for k in ('completed_inner','completed_outer','failures','completed_review'):c.pop(k,None)
write(ROOT/'CURRENT_PHASE.json',c)
p=read(proposal);p.update(status='checked_actual_FIT_controls_independently_frozen_training_started',implemented=True,engineering_checked=True,independently_frozen=True,training_started=True,
    actual_phase=str(phase),actual_graph_configs=s['grammar'],engineering_tests=tests,actual_control_gate_sha256=sha(phase/'ACTUAL_PRE_FREEZE_GATE.json'),
    frozen_session_sha256=sha(phase/'SESSION.json'),driver=driver,next_action='Review actual current-state field probability motion, shared burn/whole-bank identities and strong local transfer; no concentration/tree/depth/seed grid.')
write(proposal,p)
prefix=f'''最新阶段覆盖：shared_origin_v22已24source+78phase工程checks、三个actualFITfold配对gate及完整FIT-only feasibility通过，独立freeze已实际启动driver{driver['pid']} created{driver['created']}。优先该controller snapshot，有限阶段可能正常结束，不重启。保护actualV21固定soft Time、uniform-field Time/direct及T2森林强控；owninner真实Bayesian反馈选择shared-Time/shared-direct/同bank last三个未见分支，有限27inner+dedup blind。

新表示为整个treeensemble共享field splitting state，固定tau.1与actualV21 joint Gaussian leaves不变。p(cut j,k)=s_j/(Z_F*n_j)；Dir(currentcounts+.25) proposal必须MH支持normalizer校正sum(logZold-logZnew)，不是无校正Gibbs。当前实际topology counts，不能累积retainedbank重复观察。uniform/shared从同实际uniformfieldburn开始，shared仅burn后更新。Uniformfield与olduniformcutpair有独立对照，不能混淆先验改变和学习；不声称作者完整SBART或convergence/importance/noisefloor。仅owninner选择0或完整1，graph/stepfreeze后blindouter，pretruth须actualV21三个fullcurves/events/pred/ID/step精确和六森林精确。

完成后root审核全部source/data/model/pred/curve/STAGES hash、saved推理/双metric及完整FIT-only重建banks/events、Time/direct共享burn和同bank mean/last。亲读训练selection差、当前field概率entropy/motion/count、实际topology/函数与父子/replay，维护reviewed_jobs和因果提案。只有实际胜强父才推广；负结果当轮换实质机制，不扫alpha/fieldprior/tau/treecount/depth/seed/sweeps。899先前uniquejob完成review含controls/refits不是899算法；旧41464正常完结，无新ZIP。

'''
old=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf8');at=old.find('监督本对话 D:\\AI+钢铁')
if at<0:raise ValueError('Persistent contract')
prompt=prefix+old[at:];(ROOT/'SUPERVISOR.txt').write_text(prompt,encoding='utf8');a=read(ROOT/'AUTOMATION_UPDATE.json');a['prompt']=prompt;write(ROOT/'AUTOMATION_UPDATE.json',a)
print(dict(phase=phase.name,driver=driver,driver_alive=alive(driver),engineering_tests=78))

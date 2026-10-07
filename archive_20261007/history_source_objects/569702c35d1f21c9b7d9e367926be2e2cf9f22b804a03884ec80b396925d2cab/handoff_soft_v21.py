"""Record only actual checked and independently frozen soft training."""
from datetime import datetime, timezone, timedelta
from common import ROOT, read, write, sha, alive
phase = ROOT / 'soft_origin_v21'; s = read(phase/'SESSION.json')
tests = read(phase/'TESTS.json'); gate = read(phase/'ACTUAL_PRE_FREEZE_GATE.json')
driver = read(phase/'DRIVER.json')['identity']
if not tests['passed'] or tests['tests'] != 54 or not gate['passed'] or gate['source_sha256'] != s['sources']['soft_model.py']:
    raise ValueError('Bound independent gate missing')
now = datetime.now(timezone(timedelta(hours=8))).isoformat(); proposal = ROOT/'SOFT_POSTERIOR_ORIGIN_PROPOSAL.json'
c = read(ROOT/'CURRENT_PHASE.json')
c.update(phase=phase.name, controller=str(phase/'controller.py'), driver=driver,
    status='independently_frozen_soft_posterior_training_started', updated=now,
    previous_actual_jobs_completed_and_reviewed=849, actual_counts_at_handoff=None,
    engineering_tests=tests, engineering_tests_passed=54,
    frozen_session_sha256=sha(phase/'SESSION.json'), session_sha256=sha(phase/'SESSION.json'),
    model_source_sha256=s['sources']['soft_model.py'], driver_normal_ended=False,
    next_origin_real_training_started=True, next_independent_origin_proposal=str(proposal), next_cause_proposal=str(proposal),
    previous_review=str(ROOT/'posterior_origin_v20/FEEDBACK_REVIEW.json'), scientific_promotion=False, new_submission_created=False)
for k in ('completed_inner', 'completed_outer', 'failures', 'completed_review'): c.pop(k, None)
write(ROOT/'CURRENT_PHASE.json', c)
p = read(proposal)
p.update(status='checked_actual_FIT_controls_independently_frozen_training_started', implemented=True, engineering_checked=True,
    independently_frozen=True, training_started=True, actual_phase=str(phase), actual_graph_configs=s['grammar'],
    engineering_tests=tests, actual_control_gate_sha256=sha(phase/'ACTUAL_PRE_FREEZE_GATE.json'),
    frozen_session_sha256=sha(phase/'SESSION.json'), driver=driver,
    pre_freeze_protocol=str(ROOT/'SOFT_POSTERIOR_PRE_FREEZE_PROTOCOL.json'),
    adaptive_bandwidth_only_after_shared_fixed_burn=True, same_sweeps_not_same_likelihood_exposure=True,
    next_action='Read actual joint-soft curves, real tau/topology/function movements, same-bank/shared-burn pairing and matched strong transfer. No bandwidth/tree/depth/seed grid.')
write(proposal, p)
prefix = f'''最新阶段覆盖：soft_origin_v21已24source+54phase工程checks及三个实际FIT-fold gate通过，独立freeze并实际启动driver{driver['pid']} created{driver['created']}。优先该controller snapshot；有限阶段可能正常完成，别重启。初始18任务为actualT2/森林强控、actualV20 hard、fixedsoft Time和raw22 adaptive direct；own-inner实际Bayesian反馈排序adaptiveTime/last/predictivemedian三个未见分支，有限27inner加dedup blindouter。未完成不当完成。

新soft表示为logistic路径mass、FIT range scale/raw cut、联合相关Gaussian叶precision/积分likelihood/draw，denseGaussian/hardlimit/mass/逆转置Cholesky与MH Jacobian tests通过。固定与adaptive从同actual固定tau.1预热状态起步，adaptive只在burn后按Exp(mean.1) prior+logRW±1更新tau，same sweeps不等same likelihood曝光。固定50trees/burn64/retain64/thin2/depth4/support16/cuts16，不是作者完整SBART，无feature Dirichlet/halfCauchy/change moves与finite convergence保证。Time合法OOF offset/oldIronexact，raw22 NaNparent忽略。Full FIT-only试跑192sweep/64bank，2293grow+2228prune+5067tau接受，sumgap1.2e-15，querytruth未读。actualV20 hard源码完全同，pretruth gate须三actual fullcurves/events/pred/ID/step全exact及六森林exact。

完成后root读全部source/data/model/pred/curve/STAGES hash、saved推理/双目标metric，重建完整FIT bank验证same adaptive bank/共享burn、联合offdiag/effective support、tau与function运动；owninner0或完整1固定后blindouter，PRE_METRIC_GATE先truth。只有真实超强父才推广；不扫width/bandwidth/tree/depth/sweeps/seed。开发折复用、原689封闭、relatedreplay/noise-floor未校准、有限grammar限制如实保留。849先前actual unique jobs全review，V20仍负不重启17444，无新ZIP。

'''
old = (ROOT/'SUPERVISOR.txt').read_text(encoding='utf8'); at = old.find('监督本对话 D:\\AI+钢铁')
if at < 0: raise ValueError('Persistent contract')
prompt = prefix + old[at:]; (ROOT/'SUPERVISOR.txt').write_text(prompt, encoding='utf8')
a = read(ROOT/'AUTOMATION_UPDATE.json'); a['prompt'] = prompt; write(ROOT/'AUTOMATION_UPDATE.json', a)
print(dict(phase=phase.name, driver=driver, engineering_tests=54, actual_FIT_folds=3, driver_alive=alive(driver)))

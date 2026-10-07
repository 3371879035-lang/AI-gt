"""Register an actual checked, frozen and launched Fisher/tree mechanism."""
from datetime import datetime,timezone,timedelta
from common import ROOT,read,write,sha
phase=ROOT/'natural_origin_v17';session=read(phase/'SESSION.json');checks=read(phase/'TESTS.json')
actual=read(phase/'ACTUAL_PRE_FREEZE_GATE.json');driver=read(phase/'DRIVER.json')['identity']
if not checks['passed'] or checks['tests']!=24 or not actual['passed']:raise ValueError('Actual gates required')
current=read(ROOT/'CURRENT_PHASE.json');now=datetime.now(timezone(timedelta(hours=8))).isoformat()
current.update(phase=phase.name,controller=str(phase/'controller.py'),driver=driver,
    status='independently_frozen_natural_distribution_training_started',updated=now,
    previous_actual_jobs_completed_and_reviewed=655,actual_counts_at_handoff=None,engineering_tests=checks,engineering_tests_passed=24,
    frozen_session_sha256=sha(phase/'SESSION.json'),session_sha256=sha(phase/'SESSION.json'),
    model_source_sha256=session['sources']['natural_model.py'],driver_normal_ended=False,
    next_origin_real_training_started=True,next_independent_origin_proposal=str(ROOT/'NATURAL_DISTRIBUTION_ORIGIN_PROPOSAL.json'),
    next_cause_proposal=str(ROOT/'NATURAL_DISTRIBUTION_ORIGIN_PROPOSAL.json'),scientific_promotion=False,new_submission_created=False)
for stale in ('completed_inner','completed_outer','failures','completed_review'):current.pop(stale,None)
write(ROOT/'CURRENT_PHASE.json',current)
proposal=read(ROOT/'NATURAL_DISTRIBUTION_ORIGIN_PROPOSAL.json')
proposal.update(status='checked_actual_FIT_controls_independently_frozen_training_started',implemented=True,engineering_checked=True,
    independently_frozen=True,training_started=True,actual_phase=str(phase),actual_graph_configs=session['grammar'],engineering_tests=checks,
    actual_control_gate_sha256=sha(phase/'ACTUAL_PRE_FREEZE_GATE.json'),frozen_session_sha256=sha(phase/'SESSION.json'),driver=driver,
    source_tests_freeze_and_training_not_yet_done=False,stage_trajectory_source_bound=True)
write(ROOT/'NATURAL_DISTRIBUTION_ORIGIN_PROPOSAL.json',proposal)
prefix='''最新阶段覆盖：natural_origin_v17通过24源+24phase工程tests和三个真实FIT折短控制，独立freeze后启动driver32672，created1790897196.2334735；实际身份见DRIVER。优先绝对controller snapshot，有限阶段可能正常结束，禁止重复。score梯度FD、Fisher期望分数协方差、natural field公式/正定、FIT backtracking实际下降/unsafe reject、paired初始密度、位置scale更新、fixed不读selection、direct NaNparent、Time oldIronexact/save-load通过。真实旧森林短控exact。初始18任务含T2/森林和Gaussian ordinary/natural Time、raw22 Gaussian dual；ownfold实际反馈排序两个未见Laplace分支，预计24inner和dedup blindouter，未完成不称完成。

新机制为独立per-coordinate depth3/minleaf32树，解析Fisher自然梯度条件location/logscale学习、一个stage scalar和0.1shrinkage、20次有限FIT backtracking/64stage上限。这不是精确line-search/完整NGBoost。Gaussian ordinary/natural同初始density/同树容量，Laplace改robust likelihood。FIT原单位归一化Jacobian入NLL，direct仅raw22，Time residual使用真实FIT OOF/sameFIT query父，原Ironexact。拒绝unsafe logscale而非偷偷clipping；pointfloor1e-6明确计数、不当noise-floor。STAGES全实际更新source-bound写出且在PRE_METRIC_GATE验证hash。

完成后root audit_natural_v17.py，亲读全RESULT/STAGES和完整曲线：actual accepted/rejected step、gradient场、mu/scale运动、NLL和WMAPE、floorfraction、同foldactualstrong父子和replay。所有source/data/model/prediction/curves/stages哈希及历史controls先过gate才outertruth。有效负结果转不同机制，不扫depth/seed/stage挽救；原689封闭，dev折复用明示，官方分只记录。finite Bayesian真实inner反馈不等于完整DreamRSI/RRSI，terminal相同不宣传policy提升。

V16正常完成24inner+20blind零fail，44产物及saved NLL/medianCDF已root复核，655actual unique jobs已完成review（含ctrl/refit不是655算法）。conditionalTime对strong三fold-.02362728/-.00258503/-.01335991，selectedwinner mean-.01940128，未推广；曲线shape确实学习但FIT NLL好未转移WMAPE，拒绝重开已历史存在noncrossing auxiliary pinball。当前无新合格ZIP，不重启已完成drivers。

'''
prior=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf8');at=prior.find('监督本对话 D:\\AI+钢铁')
if at<0:raise ValueError('Persistent contract missing')
prompt=prefix+prior[at:];(ROOT/'SUPERVISOR.txt').write_text(prompt,encoding='utf8')
automation=read(ROOT/'AUTOMATION_UPDATE.json');automation['prompt']=prompt;write(ROOT/'AUTOMATION_UPDATE.json',automation)
print(dict(phase=phase.name,driver=driver,tests=24,real_training_started=True))

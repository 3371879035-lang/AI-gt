"""Register only an actually checked/frozen/launched rule phase."""
from datetime import datetime,timezone,timedelta
from common import ROOT,read,write,sha,alive
phase=ROOT/'rule_origin_v18';session=read(phase/'SESSION.json');checks=read(phase/'TESTS.json')
actual=read(phase/'ACTUAL_PRE_FREEZE_GATE.json');driver=read(phase/'DRIVER.json')['identity']
if not checks['passed'] or checks['tests']!=26 or not actual['passed']:raise ValueError('Actual gates required')
current=read(ROOT/'CURRENT_PHASE.json');now=datetime.now(timezone(timedelta(hours=8))).isoformat()
current.update(phase=phase.name,controller=str(phase/'controller.py'),driver=driver,
    status='independently_frozen_rule_ensemble_training_started',updated=now,
    previous_actual_jobs_completed_and_reviewed=699,actual_counts_at_handoff=None,
    engineering_tests=checks,engineering_tests_passed=26,frozen_session_sha256=sha(phase/'SESSION.json'),
    session_sha256=sha(phase/'SESSION.json'),model_source_sha256=session['sources']['rule_model.py'],driver_normal_ended=False,
    next_origin_real_training_started=True,next_independent_origin_proposal=str(ROOT/'RULE_ENSEMBLE_ORIGIN_PROPOSAL.json'),
    next_cause_proposal=str(ROOT/'RULE_ENSEMBLE_ORIGIN_PROPOSAL.json'),scientific_promotion=False,new_submission_created=False)
for stale in ('completed_inner','completed_outer','failures','completed_review'):current.pop(stale,None)
write(ROOT/'CURRENT_PHASE.json',current)
proposal=read(ROOT/'RULE_ENSEMBLE_ORIGIN_PROPOSAL.json')
proposal.update(status='checked_actual_FIT_controls_independently_frozen_training_started',implemented=True,engineering_checked=True,
    independently_frozen=True,training_started=True,actual_phase=str(phase),actual_graph_configs=session['grammar'],engineering_tests=checks,
    actual_control_gate_sha256=sha(phase/'ACTUAL_PRE_FREEZE_GATE.json'),frozen_session_sha256=sha(phase/'SESSION.json'),driver=driver,
    source_tests_freeze_and_training_not_yet_done=False,historical_homology_review=str(ROOT/'RULE_ENSEMBLE_HOMOLOGY.json'),
    full_equations_reviewed=[6,7,10],next_action='Review complete actual sparse solves/paired controls/curves and strong-parent transfer, not another penalty/tree grid')
write(ROOT/'RULE_ENSEMBLE_ORIGIN_PROPOSAL.json',proposal)
prefix=f'''最新阶段覆盖：rule_origin_v18已经26源+26phase tiny checks、三个真实FIT折短历史森林控制及同规则字典重构/LP primal-dual checks通过，独立freeze后实际启动driver{driver['pid']} created{driver['created']}。优先其controller snapshot，核对本任务DRIVER真实身份；有限阶段可能随后正常完成，禁止重复。初始18任务含3actualT2/forest controls、同字典leaf固定系数与joint稀疏系数、raw22独立dual。自己的真实inner反馈排序path/internal、multi-field-only与linear三未见分支，有限27inner+dedup blindouter；未完成不称完成。

实际MARS/森林源码homology已核对：连续hinge乘积＋平方损失ridge与honest邻域median不是本次离散interval AND＋全局绝对误差L1 LP，同构范围有限不声称全历史首次。新规则24 FIT半采样depth3 minleaf24树，raw22 float32保持sklearn边界语义，所有FIT路径canonical重复字段交集，规则不归一化，固定lambda .001；不是完整作者RuleFit。残差只合法OOF T2 Time输出offset且oldIronexact，raw22独立dual物理忽略末NaNparent。query特征/标签不决定字典/support/solver，owninner只选0或完成1，freeze后五字段blindouter。PRIMAL/DUAL gap/stationarity及function/coefficient movement写完整CURVES/STAGES/hash并先于truth gate。

完成后root亲自审saved artifacts、规则系数/函数变化、support/multi-field/active counts、LP certificate和全代表曲线，核对强local actualT2/forest、同字典fixed/joint与actualreplay。没有强父增益就换实质机制，不扫lambda/treecount/depth/seed。当前无新合格ZIP。原689仍封闭，dev复用/related views/noise-floor未校准明示，finiteBayesian排序不等于完整DreamRSI/RRSI，terminal相同不宣传策略提升。

V17正常完成24inner+20blind零fail全部root审，699actual unique jobs完成review含controls/refits不是699算法。Time residual全部stage0，natural相对ordinary确少过拟合但不胜T2/森林，负结果不推广，不重启已完成32672或V16。

'''
prior=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf8');at=prior.find('监督本对话 D:\\AI+钢铁')
if at<0:raise ValueError('Persistent contract missing')
prompt=prefix+prior[at:];(ROOT/'SUPERVISOR.txt').write_text(prompt,encoding='utf8')
automation=read(ROOT/'AUTOMATION_UPDATE.json');automation['prompt']=prompt;write(ROOT/'AUTOMATION_UPDATE.json',automation)
print(dict(phase=phase.name,driver=driver,source_tests=26,actual_FIT_folds=3,driver_currently_alive=alive(driver)))

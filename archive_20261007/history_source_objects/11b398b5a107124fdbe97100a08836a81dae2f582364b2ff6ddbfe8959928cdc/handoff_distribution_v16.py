"""Register only an actual frozen and launched density phase."""
from datetime import datetime,timezone,timedelta
from common import ROOT,read,write,sha
phase=ROOT/'distribution_origin_v16'
session=read(phase/'SESSION.json');checks=read(phase/'TESTS.json');actual=read(phase/'ACTUAL_PRE_FREEZE_GATE.json')
driver=read(phase/'DRIVER.json')['identity']
if not checks['passed'] or checks['tests']!=30 or not actual['passed']:raise ValueError('Real gates required')
now=datetime.now(timezone(timedelta(hours=8))).isoformat()
current=read(ROOT/'CURRENT_PHASE.json')
current.update(phase=phase.name,controller=str(phase/'controller.py'),driver=driver,
    status='independently_frozen_conditional_density_training_started',updated=now,
    previous_actual_jobs_completed_and_reviewed=611,actual_counts_at_handoff=None,engineering_tests=checks,
    engineering_tests_passed=30,frozen_session_sha256=sha(phase/'SESSION.json'),session_sha256=sha(phase/'SESSION.json'),
    model_source_sha256=session['sources']['flow_model.py'],driver_normal_ended=False,
    next_origin_real_training_started=True,next_independent_origin_proposal=str(ROOT/'CONDITIONAL_DISTRIBUTION_ORIGIN_PROPOSAL.json'),
    next_cause_proposal=str(ROOT/'CONDITIONAL_DISTRIBUTION_ORIGIN_PROPOSAL.json'),scientific_promotion=False,new_submission_created=False)
for stale in ('completed_inner','completed_outer','failures','completed_review'):current.pop(stale,None)
write(ROOT/'CURRENT_PHASE.json',current)
proposal=read(ROOT/'CONDITIONAL_DISTRIBUTION_ORIGIN_PROPOSAL.json')
proposal.update(status='checked_actual_FIT_controls_independently_frozen_training_started',implemented=True,
    engineering_checked=True,independently_frozen=True,training_started=True,actual_phase=str(phase),
    actual_graph_configs=session['grammar'],engineering_tests=checks,
    numerical_equation_review_completed=True,primary_appendix_sections_reviewed=['A.1','A.2','A.3'],
    source_tests_freeze_and_training_not_yet_done=False,actual_control_gate_sha256=sha(phase/'ACTUAL_PRE_FREEZE_GATE.json'),
    frozen_session_sha256=sha(phase/'SESSION.json'),driver=driver,
    actual_direct_coordinate='Unstandardized log target; FIT-only median initialization and conditional scale provide location/scale. Raw22 features FIT-standardized.',
    next_action='Read actual complete feedback/curves and root audit; no density-loss-only promotion')
write(ROOT/'CONDITIONAL_DISTRIBUTION_ORIGIN_PROPOSAL.json',proposal)
prefix='''最新阶段覆盖：distribution_origin_v16已通过30源+30phase工程tests和三个真实FIT折短控制，独立冻结后已启动driver36168（实际身份见DRIVER）。优先绝对controller.py snapshot，不重复。RQS正反变换/Jacobian梯度/单调性/端点identity tails/密度积分/medianCDF/高斯极限/FIT隔离/保存加载通过；实际旧森林fixed4源和轨迹exact，direct FIT与推理均忽略NaN parent，Time残差零epoch实际T2exact、oldIronexact，真实shape运动已量化。初始18任务含3强ctrl+Gaussian/shared Time及raw22 Gaussian dual，ownfold实际feedback随后排序两个未见conditional shape分支；预计24inner及dedup blindouter，未完成不得称完成。

新监督为log坐标条件NLL+原单位Jacobian，单调RQS中位数decode；条件Gaussian、共享global shape、feature-conditioned shape与独立raw22 dual配对。FIT-only标准化/初始化，8bins/3tail/32hidden/固定lr/有限64epochs非扫参。数值scale/bin/derivative floor不是noise-floor。Direct只读raw22，残差真实row-excluded FIT OOF与sameFIT query父；outer输入无querytruth，owninner先择已完成epoch/freeze再blindrefit。低NLL不当WMAPE增益，shape学习不等于泛化。

完成后先root audit_distribution_v16.py，亲读全部RESULT/完整曲线/actual强父子和replay：FIT与selection NLL/WMAPE分开、location/scale/shape变化、bin/scale饱和与tailfraction；PIT仅诊断不作reward或校准。所有blind hashes和6历史森林inner/actualT2outer先过PRE_METRIC_GATE才metrictruth。有效负结果转实质机制，不扫失败bins/seed/width/epochs。611前任务已完成review含controls/refits不是611算法，V15正常结束路由learned比fixed改善但不胜强父，不重开。

'''
prior=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf8');at=prior.find('监督本对话 D:\\AI+钢铁')
if at<0:raise ValueError('Persistent contract missing')
prompt=prefix+prior[at:];(ROOT/'SUPERVISOR.txt').write_text(prompt,encoding='utf8')
automation=read(ROOT/'AUTOMATION_UPDATE.json');automation['prompt']=prompt;write(ROOT/'AUTOMATION_UPDATE.json',automation)
print(dict(phase=phase.name,driver=driver,tests=30,training_started=True))

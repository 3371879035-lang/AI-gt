"""Register an actually checked, frozen and launched label-role phase."""
from datetime import datetime,timezone,timedelta
from common import ROOT,read,write,sha,alive

phase=ROOT/'disjoint_origin_v19'
session=read(phase/'SESSION.json');checks=read(phase/'TESTS.json')
gate=read(phase/'ACTUAL_PRE_FREEZE_GATE.json');driver=read(phase/'DRIVER.json')['identity']
if not checks['passed'] or checks['tests']!=26 or not gate['passed']:raise ValueError('Actual gates required')
if gate['source_sha256']!=session['sources']['disjoint_model.py']:raise ValueError('Model gate identity')
now=datetime.now(timezone(timedelta(hours=8))).isoformat();proposal_path=ROOT/'DISJOINT_RULE_ESTIMATION_PROPOSAL.json'
current=read(ROOT/'CURRENT_PHASE.json')
current.update(phase=phase.name,controller=str(phase/'controller.py'),driver=driver,
    status='independently_frozen_disjoint_rule_training_started',updated=now,
    previous_actual_jobs_completed_and_reviewed=749,actual_counts_at_handoff=None,
    engineering_tests=checks,engineering_tests_passed=26,frozen_session_sha256=sha(phase/'SESSION.json'),
    session_sha256=sha(phase/'SESSION.json'),model_source_sha256=session['sources']['disjoint_model.py'],
    driver_normal_ended=False,next_origin_real_training_started=True,
    next_independent_origin_proposal=str(proposal_path),next_cause_proposal=str(proposal_path),
    previous_review=str(ROOT/'rule_origin_v18/FEEDBACK_REVIEW.json'),
    scientific_promotion=False,new_submission_created=False)
for name in ('completed_inner','completed_outer','failures','completed_review'):current.pop(name,None)
write(ROOT/'CURRENT_PHASE.json',current)
proposal=read(proposal_path)
proposal.update(status='checked_actual_FIT_controls_independently_frozen_training_started',implemented=True,
    engineering_checked=True,independently_frozen=True,training_started=True,actual_phase=str(phase),
    actual_graph_configs=session['grammar'],engineering_tests=checks,driver=driver,
    actual_control_gate_sha256=sha(phase/'ACTUAL_PRE_FREEZE_GATE.json'),
    frozen_session_sha256=sha(phase/'SESSION.json'),
    historical_homology_review=str(ROOT/'DISJOINT_RULE_HOMOLOGY.json'),
    source_tests_freeze_and_training_not_yet_done=False,
    odd_FIT_rows='Both generator roles cover every FIT row; coefficient roles use equal floor(n/2) unique budgets. One odd row is generator-only.',
    next_action='Root review actual role identities, paired self/disjoint and local/joint complete curves, strong-parent transfer and replay; no penalty/tree grid.')
write(proposal_path,proposal)
prefix=f'''最新阶段覆盖：disjoint_origin_v19已26source+26phase工程checks及三个真实FIT折gate通过，独立freeze后实际启动driver{driver['pid']} created{driver['created']}。优先其controller snapshot并核对本任务DRIVER；有限阶段可能随后正常完成，不重复启动。初始18任务含actualT2/forest强控、same-A字典self/disjoint同预算head和raw22 independent dual；自己的inner反馈排序local leaf、internal path、multi-field三个未见结构，有限27inner+去重blindouter，未完成不称完成。

新机制只分离字典生成/head估计标签角色：A raw官方target生成24棵规则树，E估计全局原单位稀疏绝对损失系数，交换角色两方向平均。绝不以依赖E标签的T2残差生成A规则。T2仅合法OOF输出offset、oldIronexact；direct忽略NaN末slots。实际three-fold gate验证same-A字典、等估计样本预算、真实ID角色disjoint、E标签扰动A字典不变、same-E local起点、保存推理exact、短旧森林控制exact。奇数FIT时等预算floor(n/2)，多出一行仅参加生成；FIT全量unit常数和teacher依赖存在，不宣称端到端honesty或Wager理论成立。

完成后亲读全部source/data/model/pred/curve/STAGES哈希、实际规则/角色/稀疏LP证据、paired self/disjoint/local和强local T2/forest转移，再写reviewed_jobs及有证据cause proposal。只用自己inner冻结0/完成1，再五字段label-blind outer；PRE_METRIC_GATE先于独立metrics truth。当前没有新合格ZIP，原689封闭，dev复用/related replay/noise-floor未校准如实保留；有限Bayesian排序不等于完整论文自主源码研究，terminal同不宣传policy提升。

V18正常完成50并独立review，749actual unique jobs已review含controls/refits不是749算法。Joint系数真学习且FIT提高、selection下降，无强父收益；不重启driver42208，不扫lambda/depth/treecount/seed。RFM/crossfit RFM也已实际负，不重开冒新方向。

'''
old=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf8');index=old.find('监督本对话 D:\\AI+钢铁')
if index<0:raise ValueError('Persistent contract missing')
prompt=prefix+old[index:];(ROOT/'SUPERVISOR.txt').write_text(prompt,encoding='utf8')
automation=read(ROOT/'AUTOMATION_UPDATE.json');automation['prompt']=prompt;write(ROOT/'AUTOMATION_UPDATE.json',automation)
print(dict(phase=phase.name,driver=driver,engineering_tests=26,actual_FIT_folds=3,driver_currently_alive=alive(driver)))

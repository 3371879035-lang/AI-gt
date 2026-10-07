"""Record real frozen V23 launch and preserve only this automation's contract."""
from datetime import datetime,timezone,timedelta
from common import ROOT,read,write,sha,alive
phase=ROOT/'rank_origin_v23';s=read(phase/'SESSION.json');tests=read(phase/'TESTS.json');gate=read(phase/'ACTUAL_PRE_FREEZE_GATE.json')
driver=read(phase/'DRIVER.json')['identity']
if not tests['passed'] or tests['tests']!=98 or not gate['passed'] or gate['source_sha256']!=s['sources']['rank_model.py']:raise ValueError('Independent gate')
now=datetime.now(timezone(timedelta(hours=8))).isoformat();proposal=ROOT/'RANK_GEOMETRY_ORIGIN_PROPOSAL.json';c=read(ROOT/'CURRENT_PHASE.json')
c.update(phase=phase.name,controller=str(phase/'controller.py'),driver=driver,status='independently_frozen_rank_geometry_training_started',updated=now,
    previous_actual_jobs_completed_and_reviewed=949,actual_counts_at_handoff=None,engineering_tests=tests,engineering_tests_passed=98,
    frozen_session_sha256=sha(phase/'SESSION.json'),session_sha256=sha(phase/'SESSION.json'),model_source_sha256=s['sources']['rank_model.py'],driver_normal_ended=False,
    next_origin_real_training_started=True,next_independent_origin_proposal=str(proposal),next_cause_proposal=str(proposal),
    previous_review=str(ROOT/'shared_origin_v22/FEEDBACK_REVIEW.json'),scientific_promotion=False,new_submission_created=False)
for k in ('completed_inner','completed_outer','failures','completed_review'):c.pop(k,None)
write(ROOT/'CURRENT_PHASE.json',c)
p=read(proposal);p.update(status='checked_actual_FIT_controls_independently_frozen_training_started',implemented=True,engineering_checked=True,independently_frozen=True,training_started=True,
    actual_phase=str(phase),actual_graph_configs=s['grammar'],engineering_tests=tests,actual_control_gate_sha256=sha(phase/'ACTUAL_PRE_FREEZE_GATE.json'),
    frozen_session_sha256=sha(phase/'SESSION.json'),driver=driver,next_action='Review actual matched raw/rank and strong controls, complete curves and FIT-only state reconstruction; no parameter/seed grids.')
write(proposal,p)
prefix=f'''最新阶段覆盖：rank_origin_v23已20source+98phase工程checks、三个actualFIT配对gate及完整FIT-only feasibility通过，独立freeze已实际启动driver{driver['pid']} created{driver['created']}。优先该controller snapshot，有限阶段可能正常结束，不重复启动。保护actualV22 rawuniform/sharedTime与rawuniformdirect、T2/森林强控；owninner真实Bayesian反馈选择ranksharedTime/direct/同banklast未见三分支，有限33inner+dedup blind。

新表示：22field各自仅FITfeatures求unique knots的average tied rank，端点平均rank重新缩放0到1，常量.5，冻结piecewise-linear map，querytails clamp。对应硬FIT cutcells exact，softmass确实改变；raw/rank绝不称同actualburn，rankuniform/shared才同actualburn。固定tau.1、joint Gaussian leaves、field supportnormalizer MH不变。NODE早有quantile预处理，不冒全历史首次或完整SBART。初始tiny tied-rank test期望修正为3/7在任何官方FIT训练前；非模型效能负结果。

完成后运行root audit_rank_v23.py独立复核全部source/data/model/pred/CURVES/STAGES hash、saved推理/双metric、FIT-only rankmap/完整bank/events exact；9actualraw控制全curves/events/pred/ID/stepexact，六森林及actualT2outerexact，PRE_METRIC_GATE先truth。亲读训练selection差、rank/raw配对与strong父、actualstate/curve/replay，维护reviewed_jobs和因果提案。若未改善强父则换实质机制，不扫rank/tau/treecount/depth/seed/sweeps。949先前actualuniquejob完成review含controls/refits，不是949算法。旧38568正常结束，不恢复。

'''
old=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf8');at=old.find('监督本对话 D:\\AI+钢铁')
if at<0:raise ValueError('Persistent contract')
prompt=prefix+old[at:];(ROOT/'SUPERVISOR.txt').write_text(prompt,encoding='utf8');a=read(ROOT/'AUTOMATION_UPDATE.json');a['prompt']=prompt;write(ROOT/'AUTOMATION_UPDATE.json',a)
print(dict(phase=phase.name,driver=driver,driver_alive=alive(driver),engineering_tests=98))

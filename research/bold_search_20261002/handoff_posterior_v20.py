"""Register only the checked and independently frozen actual posterior stage."""
from datetime import datetime,timezone,timedelta
from common import ROOT,read,write,sha,alive
phase=ROOT/'posterior_origin_v20';session=read(phase/'SESSION.json');tests=read(phase/'TESTS.json')
gate=read(phase/'ACTUAL_PRE_FREEZE_GATE.json');driver=read(phase/'DRIVER.json')['identity']
if not tests['passed'] or tests['tests']!=30 or not gate['passed'] or gate['source_sha256']!=session['sources']['posterior_model.py']:raise ValueError('Actual source-bound gates')
now=datetime.now(timezone(timedelta(hours=8))).isoformat();proposal_path=ROOT/'POSTERIOR_TREE_ORIGIN_PROPOSAL.json'
current=read(ROOT/'CURRENT_PHASE.json')
current.update(phase=phase.name,controller=str(phase/'controller.py'),driver=driver,status='independently_frozen_posterior_tree_training_started',
    updated=now,previous_actual_jobs_completed_and_reviewed=799,actual_counts_at_handoff=None,
    engineering_tests=tests,engineering_tests_passed=30,frozen_session_sha256=sha(phase/'SESSION.json'),
    session_sha256=sha(phase/'SESSION.json'),model_source_sha256=session['sources']['posterior_model.py'],driver_normal_ended=False,
    next_origin_real_training_started=True,next_independent_origin_proposal=str(proposal_path),next_cause_proposal=str(proposal_path),
    previous_review=str(ROOT/'disjoint_origin_v19/FEEDBACK_REVIEW.json'),scientific_promotion=False,new_submission_created=False)
for name in ('completed_inner','completed_outer','failures','completed_review'):current.pop(name,None)
write(ROOT/'CURRENT_PHASE.json',current)
p=read(proposal_path);p.update(status='checked_actual_FIT_controls_independently_frozen_training_started',implemented=True,
    engineering_checked=True,independently_frozen=True,training_started=True,actual_phase=str(phase),actual_graph_configs=session['grammar'],
    engineering_tests=tests,actual_control_gate_sha256=sha(phase/'ACTUAL_PRE_FREEZE_GATE.json'),frozen_session_sha256=sha(phase/'SESSION.json'),driver=driver,
    historical_homology_review=str(ROOT/'POSTERIOR_TREE_HOMOLOGY.json'),
    next_action='Review full actual sampler curves, same-bank decoder pairing, same-burn topology control and strong local transfer; no prior/tree/sweep grid.')
write(proposal_path,p)
prefix=f'''最新阶段覆盖：posterior_origin_v20已30source+30phase工程checks及三个真实FIT折gate通过，独立freeze实际启动driver{driver['pid']} created{driver['created']}。优先该controller snapshot，核对本任务DRIVER身份；有限阶段可能随后正常完成不重复。初始18任务含actualT2/forest强控、同actual chain Time mean/last、raw22 independent dual mean；自己的inner真实反馈排序fixed-after-burn topology、Time/dual predictive-mixture-median三未见分支，有限27inner+dedup blindouter。未完成不称完成。

Full FIT-only预算试跑192sweep/64bank实际2131grow+2069prune，sum gap2.1e-15，querytruth未读。新机制BART式partial residual sum-of-trees，Gaussian leaf积分MH grow/prune正反q含boundary、条件leaf和inversechi variance抽样，alpha.95/beta2/k2/nu3/q.9。固定50trees/burn64/retain64/thin2/depth4/minleaf16/cuts16，truncated支持/depth和uniform feasible cut pairs均在训练前明示，不是作者完整200tree/full posterior，不承诺finite chain收敛或noise-floor。Same bank mean/last/predictive median检查exact、fixedtopology sameburnexact。Time合法rowexcludedOOF offset/oldIronexact，raw22 direct忽略NaNparent。只owninner选择0或完成1，再freeze五字段blindouter；PRE_METRIC_GATE先truth。

完成后root亲读source/data/model/pred/curve/STAGES哈希、saved inference/双目标metric、same-bank/draw解码和sameburn控制、实际grow/prune/leaf/sigma/function movement与FIT-selection间隙/自相关和replay，再维护reviewed_jobs与因果proposal。不把Gaussian model sigma当不可约noise，posterior latent median不等于predictive mixture median；未稳定胜actual强parent不推广、不扫prior/treecount/sweep/depth/seed。现在无新合格ZIP。

V19正常结束50全部独立review，799actual unique jobs已review含controls/refits不是799算法。角色隔离使两折微改善一折下降，但global coefficient refit仍三个fold FIT涨selection跌，全Time step0，winner继承为0。不要恢复16636，不重复已失败LP/ordinal/CDF/RFM。原689封闭、dev复用、related replay、noise-floor未校准与finite grammar限制保留。

'''
old=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf8');at=old.find('监督本对话 D:\\AI+钢铁')
if at<0:raise ValueError('Persistent contract')
prompt=prefix+old[at:];(ROOT/'SUPERVISOR.txt').write_text(prompt,encoding='utf8')
automation=read(ROOT/'AUTOMATION_UPDATE.json');automation['prompt']=prompt;write(ROOT/'AUTOMATION_UPDATE.json',automation)
print(dict(phase=phase.name,driver=driver,engineering_tests=30,actual_FIT_folds=3,driver_currently_alive=alive(driver)))

"""Record actual finite augmented-likelihood launch, not hypothetical progress."""
from datetime import datetime,timezone,timedelta
from common import ROOT,read,write,sha,alive
phase=ROOT/'quantile_origin_v24';s=read(phase/'SESSION.json');tests=read(phase/'TESTS.json');gate=read(phase/'ACTUAL_PRE_FREEZE_GATE.json')
driver=read(phase/'DRIVER.json')['identity']
if not tests['passed'] or tests['tests']!=122 or not gate['passed'] or gate['source_sha256']!=s['sources']['quantile_model.py']:raise ValueError('Actual engineering gate')
now=datetime.now(timezone(timedelta(hours=8))).isoformat();proposal=ROOT/'LATENT_QUANTILE_ORIGIN_PROPOSAL.json';c=read(ROOT/'CURRENT_PHASE.json')
c.update(phase=phase.name,controller=str(phase/'controller.py'),driver=driver,status='independently_frozen_latent_quantile_training_started',updated=now,
    previous_actual_jobs_completed_and_reviewed=1011,actual_counts_at_handoff=None,engineering_tests=tests,engineering_tests_passed=122,
    frozen_session_sha256=sha(phase/'SESSION.json'),session_sha256=sha(phase/'SESSION.json'),model_source_sha256=s['sources']['quantile_model.py'],driver_normal_ended=False,
    next_origin_real_training_started=True,next_independent_origin_proposal=str(proposal),next_cause_proposal=str(proposal),
    previous_review=str(ROOT/'rank_origin_v23/FEEDBACK_REVIEW.json'),scientific_promotion=False,new_submission_created=False)
for k in ('completed_inner','completed_outer','failures','completed_review'):c.pop(k,None)
write(ROOT/'CURRENT_PHASE.json',c)
p=read(proposal);p.update(status='checked_actual_FIT_controls_independently_frozen_training_started',implemented=True,engineering_checked=True,independently_frozen=True,training_started=True,
    actual_phase=str(phase),actual_graph_configs=s['grammar'],engineering_tests=tests,actual_control_gate_sha256=sha(phase/'ACTUAL_PRE_FREEZE_GATE.json'),
    frozen_session_sha256=sha(phase/'SESSION.json'),driver=driver,
    next_action='Read actual inner feedback, completed curves and matched Gaussian/strong controls; freeze then blindouter; full FIT-only state audit. No likelihood parameter or seed grid.')
write(proposal,p)
prefix=f'''最新阶段覆盖：quantile_origin_v24已完整实现，24新source数值/隔离检查及122phase工程检查通过，三个actualFIT四Gaussian短控制/三个decoder同bank、NaNparentblind/oldIron/save-load通过；完整FIT-only192sweep/64draw机制检查有真实v/sigma/topology运动。独立freeze后启动driver{driver['pid']} created{driver['created']}，优先该controller snapshot，不重复启动，有限正常结束不是故障。

新机制：p=.5 normal-exponential augmented Laplace working likelihood，vExp(mean sigma)、rNormal(0,8sigma*v)、marginal Laplace(scale2sigma)。weighted jointsoft leaf precision I/tauLeaf2+W.T D W、支持归一化正确topology MH，全部树backfit后由总FIT residual更新v/GIG和sigma/IG；querylatent积分，不用querytruth。a0=3，b0=2*FIT sigmahat，sigmahat meanabs(target-FITmedian)/2最低1e-8；初始v=sigma。uniform field、fixedtau.1、fixed有限budget。不是只给旧Gaussianbank换median，不声称完整论文/收敛/noisefloor。

实际rawV22 GaussianTime/direct与rankV23 GaussianTime/direct、T2/强森林配对控制保留。36inner有限12configs；初始8后ownfold Bayesian实际反馈排序四未见分支（rankTime/directdual/samebanklast/Laplacepredictivemedian），不以outer/official为reward。先owninner选择0/complete1后freeze graph/config/step再blindouter。全部blind/source/hash及12Gaussian fullcurve/event/pred/ID/step和六森林/actualT2gate先于metrictruth。新common复制bounded WinError5重试和先create_time后exe/cmdline两修复，旧freeze没改。

完成后root需独立audit_quantile_v24.py核对所有artifact/source/data/model/pred/CURVES/STAGES、saved推理/双metric，FIT-only rankmap及完整新chain bank/events/latents/scales exact；三个decoder确实samebank。先亲读新增结果与完整或代表曲线、actual matched父子/replay，再维护reviewed_jobs/因果提案。1011此前actualuniquejob已review含controls/refits不是1011算法。V23metadatafault原证据保留，全部62完成且仅修report/LIVE，0重复训练；22144禁止重启。

'''
old=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf8');at=old.find('监督本对话 D:\\AI+钢铁')
if at<0:raise ValueError('Persistent scope contract')
prompt=prefix+old[at:];(ROOT/'SUPERVISOR.txt').write_text(prompt,encoding='utf8')
a=read(ROOT/'AUTOMATION_UPDATE.json');a['prompt']=prompt;write(ROOT/'AUTOMATION_UPDATE.json',a)
print(dict(phase=phase.name,driver=driver,driver_alive=alive(driver),engineering_tests=122))

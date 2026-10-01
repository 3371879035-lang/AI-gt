"""Record reviewed V13 and the real identity-bound V14 stage, no process mutation."""
from datetime import datetime,timezone,timedelta
from common import ROOT,read,write,sha

review=read(ROOT/'neighborhood_origin_v13/FEEDBACK_REVIEW.json')
if not review['all_checks_passed'] or review['completed_unique_jobs']!=50:raise ValueError('Actual V13 review required')
registry=read(ROOT/'PHASES_REVIEWED.json')
phase=ROOT/'neighborhood_origin_v13'
entry=dict(phase=str(phase),unique_RESULT_count=50,failed=0,
    feedback_review_sha256=sha(phase/'FEEDBACK_REVIEW.json'),reviewed_jobs_sha256=sha(phase/'reviewed_jobs.json'))
registry['phases']=[p for p in registry['phases'] if p['phase']!=str(phase)]+[entry]
total=sum(p['unique_RESULT_count'] for p in registry['phases'])
if total!=505:raise ValueError('Unexpected reviewed total')
registry.update(total_actual_unique_jobs=total,total_actual_unique_jobs_reviewed=total)
write(ROOT/'PHASES_REVIEWED.json',registry)
proposal=read(ROOT/'NEIGHBORHOOD_RISK_PROPOSAL.json')
proposal.update(status='complete_independently_reviewed_not_promoted',implemented=True,queued=True,
    training_started=True,feedback_review=str(phase/'FEEDBACK_REVIEW.json'),
    feedback_review_sha256=sha(phase/'FEEDBACK_REVIEW.json'),scientific_promotion=False,
    completed_counts=dict(inner=27,unique_blind_outer=23,failed=0))
write(ROOT/'NEIGHBORHOOD_RISK_PROPOSAL.json',proposal)
current_phase=ROOT/'adaptive_origin_v14'
session=read(current_phase/'SESSION.json');driver=read(current_phase/'DRIVER.json')['identity']
checks=read(current_phase/'TESTS.json');now=datetime.now(timezone(timedelta(hours=8))).isoformat()
current=read(ROOT/'CURRENT_PHASE.json')
current.update(phase='adaptive_origin_v14',controller=str(current_phase/'controller.py'),driver=driver,
    status='independently_frozen_adaptive_geometry_training_started',updated=now,
    previous_actual_jobs_completed_and_reviewed=total,total_actual_unique_jobs_reviewed=total,
    actual_counts_at_handoff=None,engineering_tests=checks,engineering_tests_passed=checks['tests'],
    frozen_session_sha256=sha(current_phase/'SESSION.json'),session_sha256=sha(current_phase/'SESSION.json'),
    model_source_sha256=session['sources']['adaptive_model.py'],driver_normal_ended=False,
    completed_review=str(phase/'FEEDBACK_REVIEW.json'),previous_review=str(phase/'FEEDBACK_REVIEW.json'),
    next_origin_real_training_started=True,next_independent_origin_proposal=str(ROOT/'ADAPTIVE_GEOMETRY_PROPOSAL.json'),
    next_cause_proposal=str(ROOT/'ADAPTIVE_GEOMETRY_PROPOSAL.json'),
    scientific_promotion=False,new_submission_created=False)
for stale in ('completed_inner','completed_outer','failures'):current.pop(stale,None)
write(ROOT/'CURRENT_PHASE.json',current)
new=read(ROOT/'ADAPTIVE_GEOMETRY_PROPOSAL.json')
new.update(status='source_checked_actual_controls_verified_independently_frozen_training_started',
    implemented=True,training_started=True,actual_engineering_tests=checks,
    actual_control_gate_sha256=sha(current_phase/'ACTUAL_PRE_FREEZE_GATE.json'),
    frozen_session_sha256=sha(current_phase/'SESSION.json'),driver=driver)
write(ROOT/'ADAPTIVE_GEOMETRY_PROPOSAL.json',new)
prefix='''最新阶段覆盖：neighborhood_origin_v13已正常完成27inner+23unique blind、0fail，driver42932正常结束不重启。root独立复核50source/data/model/prediction哈希、保存推理、双目标metric、selected FIT曲线、完整新轨迹/实际父子/replay。六V12普通神经控制pred/ID/epoch/full CURVES全exact，六历史森林和actualT2 gate先于outer真值。当前505actual unique scientific jobs已完成review，含controls/refits，不是505算法。V13 inner冠军转移到outer均值对strong父-0.0065518271；SAM展开对strong三折-0.009388/-0.002860/-0.003007，第二折胜普通但未胜strong，不能提交推广。两次普通曝光也没有恢复strong收益，不延续失败SAM半径/seed/epoch扫描。

已完成6actual SAM模型的FIT-only参数几何诊断，模型/数据hash未变、不读query/selection标签。旧输出头梯度能量约77%-91%，各组参数尺度不同；它不证明失败原因。primary ASAM Algorithm1及eta稳定项已核对，新adaptive_geometry_v14以T=diag(abs(w)+.01)、delta=.05*T*T*g/||T*g||改变邻域几何，固定rho.05/eta.01无扫描。GELU非homogeneous、eta改变对称性，不宣称全论文scale-invariant保证成立；新zero-routes可能被adaptive缩小亦是反假说。normalized radius实测，不拿raw L2半径冒同尺度。

adaptive_origin_v14已通过44实际源检查+44phase检查及三个真实折短SAM controls数值轨迹exact（只排除epoch_optimizer_seconds计时字段）。新ASAM原拓扑/field展开/hiddenblock三branch，完整7网络T2公式和oldIron固定；同fold普通与旧SAM源完全不改。独立freeze并实际启动controller.py run，driver31716 created1790893221.4277456。优先当前绝对controller.py snapshot，核对自己的DRIVER身份/日志，不假定仍运行；正常完成不重启。初始27jobs含强控/普通/SAM/ASAM两结构，own-inner反馈模型随后排序一个未见hiddenblock，预计30inner、outer按角色dedup；未完成批次不能说完成。

完成后运行root audit_adaptive_v14.py并亲读全部反馈、代表曲线/同fold strongest父子/replay。必须旧普通full CURVES exact、旧SAM所有数值轨迹exact（elapsed时间不强求），source/data/capsule/输出hash和actual强控gate先过才outer metric真值。新teacher/data物理复用已审计ownFIT，不重训父、不引入全量部署权重。有效负结果换实质机制，不扫radius/seed/epoch；保存reviewed_jobs及新cause proposal。静态/learned terminal如相同不宣传policy提升，grammar exhaustion不是learned stop；related worlds/noise-floor未校准如实报告。V14目前只确认启动，尚无root独立scientific结果/提交候选。

'''
old_prompt=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf8')
prompt=prefix+old_prompt
(ROOT/'SUPERVISOR.txt').write_text(prompt,encoding='utf8')
automation=read(ROOT/'AUTOMATION_UPDATE.json');automation['prompt']=prompt
write(ROOT/'AUTOMATION_UPDATE.json',automation)
print(dict(reviewed_unique_jobs=total,phase=current['phase'],driver=driver,scientific_promotion=False))

from datetime import datetime
from common import ROOT,read,write,sha,alive,identity
p=ROOT/'robust_origin_v38';driver=read(p/'DRIVER.json')['identity']
assert alive(driver) and identity(driver['pid'])==driver
session=read(p/'SESSION.json')
for name,h in session['sources'].items():assert sha(p/'snapshot'/name)==h
count=len(list((p/'results').glob('inner_*/RESULT.json')))
outer=len(list((p/'results').glob('outer_*/RESULT.json')))
live=read(p/'LIVE.json')
record=dict(phase='robust_origin_v38',status='finite_training_active',
    driver_identity=driver,source_sha256=session['sources']['robust_model.py'],
    controller=str(p/'controller.py'),inner_completed=count,blind_completed=outer,
    running_own_workers=len(live['running']),queued=live['queued'],live=live,
    failed=[str(x.relative_to(p)) for x in (p/'results').glob('*/FAILED.json')],
    checked_at=datetime.now().astimezone().isoformat(),root_reviewed_unique_jobs=2131,
    actual_short_FIT_fits=18,model_tests=7,primitive_checks=6,
    prior_phases='V33-V37 completed, independently audited and root-reviewed; do not restore',
    next_step='read actual feedback; after REPORT launch one independent robust artifact/head audit',
    full_trajectory_audit_scope='nine representative inner trajectories fixed before training',
    no_new_submission=True)
write(ROOT/'CURRENT_PHASE.json',record)
proposal=read(ROOT/'ROBUST_CONDITIONAL_HEAD_PROPOSAL.json')
proposal.update(status='independently_frozen_finite_training_active',training_started=True,
    driver_identity=driver,frozen_sources=session['sources'],independent_freeze_before_training=True)
write(ROOT/'ROBUST_CONDITIONAL_HEAD_PROPOSAL.json',proposal)
header=f"""最新阶段：robust_origin_v38已独立冻结并native Hidden启动driver{driver['pid']} created{driver['created']}，source{session['sources']['robust_model.py']}。当前{count}inner/{outer}blind完成，{len(live['running'])}本任务worker/{live['queued']}queued，以实时snapshot为准，不能将排队或半批称完成。优先该绝对controller.py snapshot，核对自己的DRIVER创建时间/exe/cmdline及log/RESULT/FAILED，不重复启动。6数学primitive+7完整模型tests+18actualFIT短配对通过，只是工程证据。CPU/RAM动态max10单thread，不改在训snapshot，不停其他AI。

新机制是Transformer表示通过收敛smooth-absolute条件head的第一阶IFT学习；同allocation/init L2、robust停监督featuregradient（仅匹配aux训练，非等activecapacity）、robustIFT和IFT+PC。Time/dual合法rowexcludedownFITOOF offset与raw22 independent dual。delta/lambda=.01固定，全部系数含intercept惩罚；Newton/Armijo stationarity<=1e-9否则failclosed，不是exactL1或未正则median。第一阶implicit backward不是V37 MAML第二阶。120wholeFIT updates、owninner完成0/20/40/80/120择checkpoint，再freeze blindouter；训练同FIThead与MAE，不能称held-role或end-to-end honesty。query使用固定encoder/head，Time oldIronexact，direct NaNparent忽略。六actualV37episodicTime/direct fullCURVES/STAGES/pred/ID/step＋六forest＋actualT2必须先盲gate再truth。有限Bayesian吸收ownfold实际inner后排序三个PCorigin，不宣称完整TabPFN/DreamRSI；exhaustion不是learnedstop，终点同无policy提升。

全部REPORT后仅一次native Hidden启动audit_robust_v38.py并记录AUDIT_DRIVER/source/log；完成前不要加98到registry。审计全部artifact/source/data/model/pred/CURVES/STAGES、saved推理/双metric，全部selectedhead从FIT重新求解exact和stationarity；9inner完整轨迹预先固定B_time_l2/B_time_robust_implicit/B_dual_robust_implicit×3fold，在训练与任何新outer指标前已指定。不是全部NN重建。root须亲读全部新增inner曲线/outer双metric/真实strong父子/replay，维护reviewed_jobs和有证据因果proposal；solver/实现错误排除无效证据，不当模型负结果。有效负结果换实质机制，不扫delta/lambda/width/seed/epoch。在训无新结果非失败，不循环等。

V33-V37均已正常结束、独立审计和root闭环。总2131actualuniquejob已review含controls/refits，不是2131算法。V37winnerstrong[-.06238572455,0,-.01444508159]mean-.02561026871未推广；9audit代表已见aggregate后指定，不能冒盲科学预注册。旧driver/audit绝不恢复。当前没有新的official96.53或合格候选ZIP；22点验收不变。

"""
old=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf-8')
tail=old[old.rfind('监督本对话 D:\\AI+钢铁 的10月2日研究'):]
assert tail.startswith('监督本对话')
prompt=header+tail
(ROOT/'SUPERVISOR.txt').write_text(prompt,encoding='utf-8')
automation=read(ROOT/'AUTOMATION_UPDATE.json');automation['prompt']=prompt
write(ROOT/'AUTOMATION_UPDATE.json',automation)
publisher=ROOT/'publish.py';text=publisher.read_text(encoding='utf-8')
text=text.replace("'encoder_meta_v37')","'encoder_meta_v37','robust_adaptation_v38')")
text=text.replace("'encoder_meta_origin_v37'):","'encoder_meta_origin_v37','robust_origin_v38'):")
publisher.write_text(text,encoding='utf-8')
print(dict(phase=record['phase'],driver=driver,inner=count,blind=outer,
    own_workers=len(live['running']),queued=live['queued'],source=record['source_sha256']))

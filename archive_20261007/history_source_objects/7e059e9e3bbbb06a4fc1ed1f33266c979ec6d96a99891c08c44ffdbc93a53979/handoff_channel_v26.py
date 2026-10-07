"""Record actual source-frozen parallel phase and preserve the supervision contract."""
from datetime import datetime
from common import ROOT,read,write,sha,alive
phase=ROOT/'channel_origin_v26';session=read(phase/'SESSION.json');driver=read(phase/'DRIVER.json')['identity']
if not alive(driver) and not (phase/'REPORT.json').exists():raise RuntimeError('Driver requires real diagnosis')
p=read(ROOT/'CHANNEL_NORMALIZATION_ORIGIN_PROPOSAL.json')
p.update(status='independently_frozen_finite_training_started',implemented=True,engineering_checked=True,independently_frozen=True,training_started=True,
    engineering_tests=read(phase/'TESTS.json'),actual_FIT_gate_sha256=sha(phase/'ACTUAL_PRE_FREEZE_GATE.json'),
    session_sha256=sha(phase/'SESSION.json'),driver=driver,source_model_sha256=session['sources']['channel_model.py'],
    next_action='Read complete actual training feedback and strongest matched parents. After complete blind gate run independent FIT replay, no parameter sweeps.')
write(ROOT/'CHANNEL_NORMALIZATION_ORIGIN_PROPOSAL.json',p)
write(ROOT/'CURRENT_PHASE.json',dict(phase='channel_origin_v26',controller=str(phase/'controller.py'),driver=driver,
    status='frozen_finite_training_started',updated=datetime.now().astimezone().isoformat(),previous_actual_jobs_completed_and_reviewed=1129,
    counts_include_controls_and_blind_refits=True,prior_independent_audit_complete=True,engineering_tests=read(phase/'TESTS.json'),
    frozen_session_sha256=sha(phase/'SESSION.json'),previous_review=str(ROOT/'sequential_origin_v25/FEEDBACK_REVIEW.json'),
    model_source_sha256=session['sources']['channel_model.py'],scientific_promotion=False,new_submission_created=False))
prefix='''最新阶段覆盖：channel_origin_v26已28工程tests(12old+16new)+三actualFIT各六new短配对与四actualV25短轨迹控制通过，full120FIT feasibility通过，独立freeze后实际启动。driver17648身份以DRIVER/CURRENT_PHASE为准；优先绝对controller snapshot，可能有限阶段已正常结束，不盲恢复或重复训练。Sourcechannel_model/session hash绑定，旧sequential_model逐字节同V25，运行snapshot不改。

新机制为每个输入stream独立FIT populationchannel statistics，共享linear/affine参数sameactual初始化/数量，初始和3masked输入共4statbuffers不混用；privateGLU也各自FITstats。Processing-only保留attentiveLayerNorm，all再改attentivechannel；uniform/sparse Time和raw22direct共6新recipe+4actualLNcontrol+3强控，39inner，四ownfold真实反馈波Bayesian选择后续四未见sparse分支。固定width32/decision16/3steps/120FIT/checkpoints0,20,40,80,120/entropy.001/lr.002/decay.0001，无参数扫。每checkpoint以当前权重/FITfeatures recalibrate，不动参数，再frozen eval query。FIT群体有偏var，eps1e-5，无EMA/ghostBN/完整TabNetclaim。querygroup/labels不进buffers，directNaNblind/oldIronexact。

完成先PRE_METRIC_GATE：12actualV25LN fullCURVES/events/pred/ID/epoch exact、六强森林fullCURVES和actualT2、所有blindartifact hashes、actualpairedinit/exposure；再metrictruth。audit_channel_v26.py已准备，独立重建所有new和LN完整FIT轨迹/保存state/双metric，只在REPORT+gate后用launch_channel_audit_v26.py隐藏启动。记录AUDIT_DRIVER PID/create/exe/cmdline与logs/COMPLETED/FAILED，不能重复；完整审计未完成不得称全部independentreview完成。root亲读新全部RESULT、代表曲线mask/grad/calibration/训练-selection间隙、同fold actual父子/replay，维护reviewed_jobs/registry和因果proposal。有效负就换不同机制，不扫失败norm/seed/epoch；协议错修复排除无效证据。上一V25共50已独立review、1129actualuniquejob先前已完成review，含controls/refits不是1129算法；V25/audit正常完成不重启。当前机制只是假说，未有candidate成绩或新ZIP。

'''
old=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf8');at=old.find('监督本对话 D:\\AI+钢铁')
if at<0:raise ValueError('Persistent contract')
prompt=prefix+old[at:];(ROOT/'SUPERVISOR.txt').write_text(prompt,encoding='utf8')
a=read(ROOT/'AUTOMATION_UPDATE.json');a['prompt']=prompt;write(ROOT/'AUTOMATION_UPDATE.json',a)
pub=(ROOT/'publish.py').read_text(encoding='utf8')
pub=pub.replace("'sequential_attention_v25'):","'sequential_attention_v25','channel_normalization_v26'):")
pub=pub.replace("'sequential_attention_v25') and","'sequential_attention_v25','channel_normalization_v26') and")
pub=pub.replace("'sequential_origin_v25'):","'sequential_origin_v25','channel_origin_v26'):")
(ROOT/'publish.py').write_text(pub,encoding='utf8')
print(dict(real_driver=driver,frozen_session_sha256=sha(phase/'SESSION.json'),training_started=True,previous_actual_jobs_reviewed=1129))

"""Record real frozen driver and keep half-hour supervision scoped to this task."""
from datetime import datetime
from common import ROOT,read,write,sha,alive
phase=ROOT/'sequential_origin_v25';session=read(phase/'SESSION.json');driver=read(phase/'DRIVER.json')['identity']
if not alive(driver) and not (phase/'REPORT.json').exists():raise RuntimeError('Driver requires real diagnosis')
p=read(ROOT/'SEQUENTIAL_ATTENTION_ORIGIN_PROPOSAL.json')
p.update(status='independently_frozen_finite_training_started',implemented=True,engineering_checked=True,independently_frozen=True,training_started=True,
    engineering_tests=read(phase/'TESTS.json'),actual_FIT_gate_sha256=sha(phase/'ACTUAL_PRE_FREEZE_GATE.json'),
    session_sha256=sha(phase/'SESSION.json'),driver=driver,source_model_sha256=session['sources']['sequential_model.py'],
    next_action='Review actual finite neural trajectories and matched strong parents; full FIT replay after blind gate. No parameter rescue sweeps.')
write(ROOT/'SEQUENTIAL_ATTENTION_ORIGIN_PROPOSAL.json',p)
write(ROOT/'CURRENT_PHASE.json',dict(phase='sequential_origin_v25',controller=str(phase/'controller.py'),driver=driver,
    status='frozen_finite_training_started',updated=datetime.now().astimezone().isoformat(),previous_actual_jobs_completed_and_reviewed=1079,
    counts_include_controls_and_blind_refits=True,prior_independent_audit_complete=True,engineering_tests=read(phase/'TESTS.json'),
    frozen_session_sha256=sha(phase/'SESSION.json'),previous_review=str(ROOT/'quantile_origin_v24/FEEDBACK_REVIEW.json'),
    model_source_sha256=session['sources']['sequential_model.py'],scientific_promotion=False,new_submission_created=False))
prefix='''最新阶段覆盖：V24已独立审计及root曲线解读完成，68产物源/数据/模型/预测/曲线/stages全核对，完整FIT-onlyGaussian和normal-exponential链/latent/scales/rankmap/events exact；1011+68=1079actualuniquejobs已review，含controls/refits不是1079算法。V24和audit driver正常结束，绝不恢复或重跑。全部Time0，rankdirect对strong三折-.594534/-1.014285/-.717714，winner0继承，不推广不出ZIP。

新sequential_origin_v25已12工程tests+三个actualFIT六组短配对检查通过，full120FIT feasibility通过，独立freeze后真实启动。driver身份见CURRENT_PHASE/DRIVER，不假设一直在训，优先controller snapshot；有限正常结束不当故障、不重启。新机制为TabNet借鉴的sample-conditioned sparsemax mask、precedingstate/shared2GLU/private2GLU和sumReLUdecision；uniform/sparse-noReuse/reuse gamma1.5实际同初始化预算，Time合法OOFoffset及raw22directdual共6新配方+3强控，27inner，两反馈波有限Bayesian安排reuse两个未见分支。FIT standardization/rowwiseLayerNorm/MAE是明确adaptation，不是完整原论文或TabPFN外部权重。固定width32/decision16/3steps/120FITepochs，owninner只选完成0/20/40/80/120，entropy.001/lr.002/decay.0001不扫参数。querygroup不改统计，directNaNparentblind，TimeoldIronexact。

源码mask梯度检查最初用了inactive单列，已改非恒定全通道探针；所有12final checks过，源模型未因此改动，发生在任何官方训练前，不当模型负证据。SEQUENTIAL_PRE_FREEZE_REPAIR留证。模型真实mask/state/gradient/functionmotion记录每epoch与checkpoint。完成先查全部盲hash/实际strong历史fullcurve精确控制及配对initial/exposure，再metrictruth。audit_sequential_v25.py已写，只有REPORT+PRE_METRIC_GATE后可调用，重建全部新inner/outer完整FIT轨迹和保存网络，不能更改checkpoint/reward。先root亲读反馈，maintain reviewed_jobs/registry，若负当轮改不同实质机制，不扫width/depth/seed/epoch/entropy参数。未完成不得称审计完成或新候选。

'''
old=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf8');at=old.find('监督本对话 D:\\AI+钢铁')
if at<0:raise ValueError('Persistent contract')
prompt=prefix+old[at:];(ROOT/'SUPERVISOR.txt').write_text(prompt,encoding='utf8')
a=read(ROOT/'AUTOMATION_UPDATE.json');a['prompt']=prompt;write(ROOT/'AUTOMATION_UPDATE.json',a)
pub=(ROOT/'publish.py').read_text(encoding='utf8')
pub=pub.replace("'SEQUENTIAL_ATTENTION_ORIGIN_PROPOSAL.json'}","'SEQUENTIAL_ATTENTION_ORIGIN_PROPOSAL.json','SEQUENTIAL_PRE_FREEZE_REPAIR.json'}")
pub=pub.replace("'latent_quantile_v24'):","'latent_quantile_v24','sequential_attention_v25'):")
pub=pub.replace("'rank_geometry_v23','latent_quantile_v24') and","'rank_geometry_v23','latent_quantile_v24','sequential_attention_v25') and")
pub=pub.replace("'rank_origin_v23','quantile_origin_v24'):","'rank_origin_v23','quantile_origin_v24','sequential_origin_v25'):")
(ROOT/'publish.py').write_text(pub,encoding='utf8')
print(dict(real_driver=driver,frozen_session_sha256=sha(phase/'SESSION.json'),finite_training_started=True,previous_actual_jobs_reviewed=1079))

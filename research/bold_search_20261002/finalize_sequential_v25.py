"""Record a valid negative neural mechanism and the next distinct coordinate hypothesis."""
from datetime import datetime
from common import ROOT,read,write,sha,alive
phase=ROOT/'sequential_origin_v25';r=read(phase/'FEEDBACK_REVIEW.json')
if not read(phase/'AUDIT_COMPLETED.json')['complete'] or not r['all_checks_passed'] or r['completed_unique_jobs']!=50:
    raise ValueError('Complete independent actual audit required')
if alive(read(phase/'DRIVER.json')['identity']):raise RuntimeError('Completed driver still active')
findings=[
    'All50 artifacts source/data/model/pred/curve/event hashes and saved inference/metrics independently checked. Every new neural inner/outer FIT trajectory and learned tensor state rebuilt exactly, no reselection.',
    'All paired modes share actual initialization/preprocessing and120 FIT steps. Actual masks, prior states, shared gradients and learned functions move. No inactive-optimizer explanation.',
    'Time residual dev0 sparse inner96.139932 over actual strong96.132751, but frozen outer -.243944. Uniform outer-.013863, reuse-.067647. Dev1/2 all Time checkpoints0; no promotion.',
    'Full120 Time FIT rises96.54-96.93 while inner95.82-96.20. Strong evidence for this residual recipe failing to transfer beyond FIT, not proof of all remaining error being overfit.',
    'Sparse independent direct completed inner is1.97/2.13/2.40 below paired uniform. Reuse further lowers it1.30/.65/1.22. Direct FIT also below strong control, so pure regularization is not established as a fix.',
    'Independent uniform direct outer is2.04/2.14/2.23 below strong, sparse3.94/4.28/5.13 below. Their selected epochs/config came only from own-inner.',
    'Masks collapse from roughly2.2-2.8 active fields toward1.1-1.3 per decision. This is descriptive, not proof these fields are irrelevant or sparsity caused the error.',
    'Full source is an explicit LayerNorm adaptation; original TabNet primary architecture uses per-channel BN/ghostBN. LayerNorm removes each row hidden mean/amplitude; channel-normalized processing may retain different information. Benefit and failure causality remain hypotheses.',
    'Do not sweep failing width/depth/entropy/gamma/seed/epochs. Test distinct normalization state architecture with proper FIT-only stream statistics and paired original controls.',
    'Stage winner mean versus strong-.0813147950 is driven by dev0 selection reversal; other folds inherit previous winners. Learned/static finite replay terminal equal; no policy improvement claim.',
    'Original689 sealed, official score excluded, repeated development folds/related worlds/noise-floor not calibrated explicit.'
]
r.update(root_interpretation_complete=True,promotion_requires_root_interpretation=False,causal_findings=findings,scientific_promotion=False)
write(phase/'FEEDBACK_REVIEW.json',r)
reg=read(ROOT/'PHASES_REVIEWED.json');entry=dict(phase=str(phase),unique_RESULT_count=50,failed=0,
    feedback_review_sha256=sha(phase/'FEEDBACK_REVIEW.json'),reviewed_jobs_sha256=sha(phase/'reviewed_jobs.json'))
reg['phases']=[x for x in reg['phases'] if x['phase']!=str(phase)]+[entry]
total=sum(x['unique_RESULT_count'] for x in reg['phases'])
if total!=1129:raise ValueError('Actual unique count drift')
reg.update(total_actual_unique_jobs=total,total_actual_unique_jobs_reviewed=total);write(ROOT/'PHASES_REVIEWED.json',reg)
p=read(ROOT/'SEQUENTIAL_ATTENTION_ORIGIN_PROPOSAL.json');p.update(status='complete_independently_reviewed_not_promoted',
    completed_counts=dict(inner=27,unique_blind_outer=23,failed=0),feedback_review=str(phase/'FEEDBACK_REVIEW.json'),
    feedback_review_sha256=sha(phase/'FEEDBACK_REVIEW.json'),driver_normal_ended=True,scientific_promotion=False,
    next_action='Different normalization-state architecture, not failed mask/capacity parameter or seed sweep.')
write(ROOT/'SEQUENTIAL_ATTENTION_ORIGIN_PROPOSAL.json',p)
nextp=dict(status='causal_proposal_not_implemented',implemented=False,engineering_checked=False,independently_frozen=False,training_started=False,
    created=datetime.now().astimezone().isoformat(),mechanism='Stream-specific FIT population channel normalization with shared linear feature processing',
    actual_source=str(phase/'FEEDBACK_REVIEW.json'),actual_source_sha256=sha(phase/'FEEDBACK_REVIEW.json'),
    actual_pre_metric_gate_sha256=sha(phase/'PRE_METRIC_GATE.json'),evidence=findings,
    hypothesis_not_proven='Row-wise LayerNorm discards hidden row mean/scale and changes the meaning of multiplicative feature masks. FIT per-channel population normalization with separate initial/masked-step statistics can preserve those coordinates. Existing evidence does not prove this caused the V25 gap or that BN solves it.',
    primary_sources=[dict(title='TabNet: Attentive Interpretable Tabular Learning',url='https://arxiv.org/pdf/1908.07442',
        inspected=['pp.3-5 Figure4 FC-BN-GLU','feature-processing BN and ghostBN','attentive FC-BN-sparsemax'],
        scope='Borrow channel-wise normalization, not full author model. Full-FIT population buffers/recalibration are declared own adaptations, not exact ghostBN implementation.')],
    historical_homology=dict(scope='Narrow four own research directories; no global novelty claim',
        actual_existing=['V25 row-wise LayerNorm model','Earlier feature Attention, PC, NODE and parameter-risk methods'],
        matching_sequential_population_channel_source_found=False,
        distinction='Change normalization state and preserved coordinates. Shared linear weights require different FIT statistics for the initial and each masked-step distribution; do not silently use last-call stats for every stream.'),
    declined_current_alternative=dict(method='Generic mixup regularization',url='https://arxiv.org/abs/1710.09412',
        reason='Primary convex interpolation inspected. Direct also fits poorly; better first isolate declared normalization adaptation. Not proved inappropriate, not claimed experimentally failed.'),
    declared_protocol=dict(
        shared='Keep shared first/two GLU linear tensors and private step transforms. Per-stream channel means/variances from actual FIT forward only, separate initial and masked-step buffers.',
        stats='Every optimization exposure uses FIT rows only. Before each own-inner checkpoint, recalibrate current weights with FIT features only, then freeze eval buffers. Query rows never recompute any mean/variance; arbitrary query grouping must be invariant.',
        formulas='Channel mean over FIT rows and population biased variance; divide by sqrt(var+eps), with registered affine parameters. No EMA/ghostBN claim; samplewise LayerNorm actual controls unchanged.',
        parameters='Same actual linear/affine initialization where shapes match, disclose added/changed normalization buffers and any per-stream affine parameter count. Equal epoch/exposure capacity; no norm hyperparameter grid.',
        processing_control='FIT channel normalization in GLU processing only with original rowwise attentive normalization retained.',
        attentive_contrast='Additional FIT channel normalization in attentive FC output, separating processing from mask-logit normalization.',
        branches=['actual V25 uniform/sparse Time and direct controls','channel processing uniform/sparse Time and independent raw22 direct','processing+attentive channel sparse Time/direct','actual T2/strong forests'],
        residual='Lawful row-excluded FIT T2/same-FIT query offset only; original Iron exact. Direct ignores NaN parent slots. No full deployment teacher in folds.',
        selection='Same fixed capacity/120 FIT budget/checkpoints as own actual parent; only owninner selects completed checkpoint; freeze before blind outer. No official or outer as reward.',
        tests=['Analytic channel affine normalization and gradients','Separate stream means/variances with shared linear tensor','FIT/query label and grouping invariance','Recalibration no optimizer updates and source/FIT buffers only','Exact actual V25 LN full trajectories and six strong controls','Save/load/directNaNblind/oldIronexact'],
        scope='Normalization-state mechanism, not a promise of generalization, full TabNet, or tuning failing entropy/seed/epoch.'),
    original689_used=False,official_score_used=False,external_data_or_weights=False,RL_used=False,
    scientific_promotion=False,new_submission_created=False,noise_floor_calibrated=False,
    next_action='Implement separate FIT stream statistics, meaningful numerical/isolation tests and actual old-LN controls; independently freeze limited parallel phase. No source/check/freeze/training done yet.')
np=ROOT/'CHANNEL_NORMALIZATION_ORIGIN_PROPOSAL.json';write(np,nextp)
c=read(ROOT/'CURRENT_PHASE.json');c.update(status='complete_independently_reviewed_not_promoted',driver_normal_ended=True,driver_ended=True,
    completed_inner=27,completed_outer=23,failures=0,total_actual_unique_jobs_reviewed=1129,
    independent_new_phase_review_complete=True,next_cause_proposal=str(np),next_independent_origin_proposal=str(np),next_origin_real_training_started=False,
    actual_counts_at_handoff=dict(inner=27,unique_blind_outer=23,failed=0),completed_review=str(phase/'FEEDBACK_REVIEW.json'))
write(ROOT/'CURRENT_PHASE.json',c)
prefix='''最新实测覆盖：sequential_origin_v25已正常完成27inner+23unique blind、0fail，driver28568正常结束，禁止重启。root独立复核全部50source/data/model/pred/CURVES/STAGES hash、saved推理/双目标metric，重建全部新neural inner/outer完整FIT轨迹与网络tensors exact。实际同初始化/120exposure三组配对、六历史森林fullCURVES及actualT2outer exact；PRE_METRIC_GATE先truth。1129actualuniquejob已review，含controls/refits不是1129算法。

Time sparse dev0 inner96.139932略胜strong96.132751，冻结outer-.243944；uniform-.013863/reuse-.067647，另两fold全部Time0。Full120 FIT96.54-96.93、inner95.82-96.20。独立direct sparse比uniform inner低1.97/2.13/2.40，reuse更低；direct FIT也弱，不能说只是过拟合。掩码、梯度、共享state/函数确实变化，activefield约2.2-2.8跌到1.1-1.3是诊断而非原因证明。winner均值-.0813147950对strong，static/learnedterminal同，不推广不出新ZIP、不扫width/depth/entropy/gamma/seed/epoch。

最新CHANNEL_NORMALIZATION_ORIGIN_PROPOSAL.json仅提案，源码/check/freeze/训练未做。PrimaryTabNet FC-BN-GLU/ghostBN已再读；V25LayerNorm是声明adaptation，下一改变为FIT-only per-channel population normalization，保留sharedlinear、initial和每maskedstep必须各自统计buffer，不能共享last-call stats。GLUchannel-only和additional attentivechannel分别配对，uniform/sparse Time及raw22direct，actualV25LN fulltrajectory controls必需。每epoch只FIT优化，checkpoint用当前权重/FITfeatures recalibrate后frozenqueryeval；不得querybatch统计/标签，不冒完整ghostBN/完整TabNet。先正确归一化/梯度、共享tensor独立streamstat、recalibration不动optimizer/FIT-query隔离、querygroup/save-load/oldIron/directNaNtests，再freeze有限动态并行。矩阵坐标/幅值损失是待证假说，不证明它解释失败。Genericmixup primary已读但没有实测，不冒称其失败；先隔离规范化表示。当前无模型在训，正常完成非daemon故障，下一半小时落实这条有依据的新机制，仍22点验收。

'''
old=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf8');at=old.find('监督本对话 D:\\AI+钢铁')
if at<0:raise ValueError('Persistent contract')
prompt=prefix+old[at:];(ROOT/'SUPERVISOR.txt').write_text(prompt,encoding='utf8')
a=read(ROOT/'AUTOMATION_UPDATE.json');a['prompt']=prompt;write(ROOT/'AUTOMATION_UPDATE.json',a)
pub=(ROOT/'publish.py').read_text(encoding='utf8').replace("'SEQUENTIAL_PRE_FREEZE_REPAIR.json'}","'SEQUENTIAL_PRE_FREEZE_REPAIR.json','CHANNEL_NORMALIZATION_ORIGIN_PROPOSAL.json'}")
(ROOT/'publish.py').write_text(pub,encoding='utf8')
print(dict(status='complete_independent_review_not_promoted',actual_total_unique_jobs=1129,next_proposal=str(np),next_training_started=False))

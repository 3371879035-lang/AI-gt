"""Bind independently audited rank evidence to a different likelihood mechanism."""
from datetime import datetime,timezone,timedelta
from common import ROOT,read,write,sha
phase=ROOT/'rank_origin_v23';review=read(phase/'FEEDBACK_REVIEW.json')
if not review['all_checks_passed'] or review['completed_unique_jobs']!=62 or len(read(phase/'reviewed_jobs.json')['reviewed'])!=62:raise ValueError('Complete source-bound audit required')
paired=review['paired_comparisons']
if any(not p['same_actual_learned_bank_mean_last'] or not p['same_actual_rank_uniform_field_burn_Time_and_dual'] for p in paired):raise ValueError('Actual pairing')
direct=[p['completed_rank_minus_raw_uniform_direct_inner'] for p in paired]
time=[p['completed_rank_minus_raw_shared_Time_inner'] for p in paired]
outer=[p['deltas_vs_actual_strong_parent']['R_direct_shared'] for p in paired]
if any(p['selected_steps'][n]!=0 for p in paired for n in ('R_time_uniform','R_time_shared','R_time_last')):raise ValueError('Review unexpected valid branch before interpreting')
findings=[
    'Completed33inner+29unique blind,0trainingfail. All62source/data/model/pred/CURVES/STAGES audited; actual FIT rank maps and full rejected banks/events reconstructed exactly without reselection.',
    'Nine actual raw V22 controls full events/curves/predictions/IDs/steps exact; six historical forests and actualT2outer exact. PRE_METRIC_GATE preceded metrictruth.',
    'Rank coordinate maps use only own FIT features; hard FIT support cells remain exact while soft geometry changes. Rank uniform/shared share actual burn; raw/rank do not.',
    'Completed rank-vs-raw uniform independent direct inner changes '+repr(direct)+'. This is a representation benefit relative to its own control, not strong-parent improvement.',
    'Completed rank-vs-raw shared Time inner changes '+repr(time)+'. All rank Time mean/last/uniform branches chose0; no Time improvement over samefold lawful T2.',
    'Frozen independent rank-shared direct outer changes against strong actual parent '+repr(outer)+'. Still negative; do not promote.',
    'Stagewinner mean versus strong0 is inherited old forests/zeroT2. Static/learned terminal replay agrees; no demonstrated policy uplift.',
    'Windows WinError5 interrupted atomic LIVE metadata replacement after all jobs had been started. All62 completed normally; recovered only report/review after checking own process identities, original failure preserved. No training/config/checkpoint changes or repeated jobs.',
    'Residual models improve FIT but not owninner. Independent direct remains below strong parent despite representation progress. This is not proof of irreducible noise or that all remaining error is overfitting.',
    'Gaussian shared-soft posterior models conditional means; WMAPE depends on absolute errors. Existing Laplace NGBoost and measurement weighted medians do not integrate a row-level normal-exponential latent likelihood together with soft tree topology. This likelihood mismatch is a testable hypothesis, not an established explanation.',
    'Finite chains/related history/reused devfolds/noise-floor uncalibrated remain explicit; original689 sealed and official/querytruth excluded from training and policy reward.'
]
review.update(causal_findings=findings,root_interpretation_complete=True,promotion_requires_root_interpretation=False,scientific_promotion=False,
    metadata_only_recovery=str(ROOT/'RANK_METADATA_REPAIR.json'));write(phase/'FEEDBACK_REVIEW.json',review)
registry=read(ROOT/'PHASES_REVIEWED.json');entry=dict(phase=str(phase),unique_RESULT_count=62,failed=0,feedback_review_sha256=sha(phase/'FEEDBACK_REVIEW.json'),reviewed_jobs_sha256=sha(phase/'reviewed_jobs.json'))
registry['phases']=[p for p in registry['phases'] if p['phase']!=str(phase)]+[entry]
total=sum(p['unique_RESULT_count'] for p in registry['phases'])
if total!=1011:raise ValueError('Actual unique job registry drift')
registry.update(total_actual_unique_jobs=total,total_actual_unique_jobs_reviewed=total);write(ROOT/'PHASES_REVIEWED.json',registry)
p=read(ROOT/'RANK_GEOMETRY_ORIGIN_PROPOSAL.json');p.update(status='complete_independently_reviewed_not_promoted',completed_counts=dict(inner=33,unique_blind_outer=29,failed=0),
    feedback_review=str(phase/'FEEDBACK_REVIEW.json'),feedback_review_sha256=sha(phase/'FEEDBACK_REVIEW.json'),driver_normal_ended=False,metadata_only_recovery=str(ROOT/'RANK_METADATA_REPAIR.json'),
    scientific_promotion=False,next_action='Change latent likelihood rather than rank/tau/treecount/depth/seed/sweeps grid.');write(ROOT/'RANK_GEOMETRY_ORIGIN_PROPOSAL.json',p)
now=datetime.now(timezone(timedelta(hours=8))).isoformat();proposal_path=ROOT/'LATENT_QUANTILE_ORIGIN_PROPOSAL.json'
proposal=dict(status='causal_proposal_not_implemented',implemented=False,engineering_checked=False,independently_frozen=False,training_started=False,created=now,
    mechanism='Normal-exponential augmented median likelihood within joint soft posterior trees',actual_source=str(phase/'FEEDBACK_REVIEW.json'),actual_source_sha256=sha(phase/'FEEDBACK_REVIEW.json'),evidence=findings,
    hypothesis_not_proven='The Gaussian posterior mean risk may spend capacity on a different target functional than original-unit absolute error. A median Laplace working likelihood changes FIT row precision and topology posterior, not merely decoding an old Gaussian bank. It need not improve WMAPE and does not prove the previous failure cause.',
    primary_sources=[dict(title='Kozumi/Kobayashi Gibbs sampling methods for Bayesian quantile regression',url='https://www.b.kobe-u.ac.jp/papers_files/2009_02.pdf',inspected=['Section2.1 Proposition eq4','Section2.2 eq7-9','Section3.1 eq10-13'],
        scope='Borrow median p=.5 normal-exponential augmentation; deriving soft-tree conditional likelihood is own work, not the authors full linear sampler or original BART/SBART.')],
    historical_homology=dict(scope='Narrow own four research directories; no global novelty claim',existing=[
        'natural_distribution_v17/model.py has deterministic Laplace NLL natural-gradient boosting.',
        'afternoon_dream_20261001/measurement_pc_v4/measurement_model.py has Laplace measurement energy and weighted median.',
        'Rule/forest heads already optimize absolute error; ordinal/CDF and flow-based densities exist.'],
        absent_in_narrow_search='No geninvgauss/Kozumi/normal-exponential joint soft posterior implementation found.',
        distinction='FIT-row latent exponential variances, weighted correlated Gaussian leaf integration/draw, support-corrected topology posterior, sampled common scale and retained function bank. Not just renaming Laplace point loss, conditional scale network or median decoder.'),
    declared_protocol=dict(p=.5,theta=0.,tau_squared=8.,
        hierarchy='v_i~Exp(mean sigma); r_i|v_i,sigma~Normal(0,8*sigma*v_i). Marginal Laplace(scale2*sigma), NLL=constant+abs(r_i)/(2*sigma).',
        latent_conditional='v_i~GIG(lambda=.5,chi=r_i^2/(8*sigma),psi=2/sigma). r_i=0 uses exact Gamma(shape=.5,scale=sigma) limit; no arbitrary clipping to fake the posterior.',
        scale_conditional='sigma prior IG(a0,b0); conditional IG(a0+1.5*n,b0+sum(v_i+r_i^2/(16*v_i))). Declare a0=3 and FIT-only initial scale calibration before freeze.',
        leaf_conditional='For actual soft path design W and fixed Gaussian leaf prior tauLeaf2: P=I/tauLeaf2+W.T*diag(1/(8*sigma*v))*W; mean=P^-1*W.T*diag(precision)*partialResidual. Joint correlated posterior and integrated likelihood must match dense covariance.',
        topology='MH uses weighted integrated Gaussian likelihood conditional on global row latent v and sigma plus actual support-corrected field prior and forward/reverse probabilities. Update v using total FIT residual only after backfitting all trees. No independent-leaf shortcut.',
        decoded_points='Same actual Laplace chain mean/last and true predictive Laplace mixture median separated; query latent row variables are integrated, never inferred from query targets.',
        origin='Independent direct raw22 and legitimate row-excluded FIT T2 Time offset; oldIronexact. FIT-rank map optional paired representation frozen from FIT only, not a knot/width grid.',
        selection='Owninner only chooses0orcomplete1; graph/decoder/step freeze then blindouter; original689 remains sealed. Reused devfolds explicit.'),
    finite_branches=['Actual T2 and strongest samefold forests',
        'Exact actual V22 raw uniform Gaussian Time/direct and V23 rank uniform Gaussian Time/direct controls',
        'Augmented Laplace raw-coordinate uniform-field Time',
        'Augmented Laplace FIT-rank uniform-field Time and independent direct dual',
        'Same actual rank Laplace Time bank last and predictive mixture median controls'],
    necessary_engineering_checks=['Normal-exponential marginal numerical integral equals Laplace density/median; CDF mixture median exact.',
        'GIG moments/density and zero residual Gamma limit; sigma full conditional matches log-joint ratios; positive finite sampling.',
        'Weighted joint leaf posterior/integrated likelihood vs dense covariance, scalar conjugate case and leaf correlated draws.',
        'Weighted topology MH detailed balance/support correction, global partial residual total invariant and actual FIT latent/scale/function motion.',
        'Query/selection perturbation cannot alter FIT map/sampler, frozen refit ignores selection, raw direct NaN parent blind/oldIron/save-load exact.',
        'Actual Gaussian controls full curves/events/pred/ID/step exact before metric truth; independently reconstruct complete new FIT-only states.',
        'Repair status writer bounded PermissionError retry in next source before freeze; process identity verifies creation time before reading executable/cmdline. Never edit old frozen sources.'],
    constraints=['Only official FIT data/local self-trained weights; no externalweights/data/onlineAPI/RL/GPU/test inversion.',
        'Fixed finite likelihood treatment not alpha/tau/depth/treecount/seed grid.',
        'Finite Gibbs/MH chain does not establish convergence, uncertainty calibration, irreducible noise or guaranteed WMAPE improvement.',
        'Private FIT maps, latent row variables and model banks are not published; source and aggregate evidence only.'],
    external_data_or_weights=False,official_score_used=False,scientific_promotion=False,new_submission_created=False,noise_floor_calibrated=False,
    next_action='Read primary equations and historical same mechanisms, implement weighted augmented likelihood with necessary checks then independently freeze finite parallel research. Source/check/freeze/training not done.')
primitives=read(ROOT/'LATENT_QUANTILE_PRIMITIVE_GATE.json')
if not primitives['passed'] or primitives['tests']!=8 or primitives['training_started']:raise ValueError('Numerical prerequisites')
proposal['prepared_numerical_prerequisites']=dict(report=str(ROOT/'LATENT_QUANTILE_PRIMITIVE_GATE.json'),report_sha256=sha(ROOT/'LATENT_QUANTILE_PRIMITIVE_GATE.json'),
    tests=8,full_model_implemented=False,official_FIT_read=False)
write(proposal_path,proposal)
c=read(ROOT/'CURRENT_PHASE.json');c.update(status='complete_independently_reviewed_not_promoted',updated=now,total_actual_unique_jobs_reviewed=1011,
    actual_counts_at_handoff=dict(inner=33,unique_blind_outer=29,failed=0),driver_normal_ended=False,driver_ended=True,completed_inner=33,completed_outer=29,failures=0,
    metadata_only_recovery=str(ROOT/'RANK_METADATA_REPAIR.json'),completed_review=str(phase/'FEEDBACK_REVIEW.json'),next_independent_origin_proposal=str(proposal_path),next_cause_proposal=str(proposal_path),
    next_origin_real_training_started=False,scientific_promotion=False,new_submission_created=False);write(ROOT/'CURRENT_PHASE.json',c)
prefix='''最新实测覆盖：rank_origin_v23完成33inner+29unique blind、0训练fail。driver22144因LIVE原子写入WinError5提前退出；所有任务已正常产出，核对本任务创建时间/exe/cmdline均结束后仅恢复报告/review，原DRIVER_FAILED和RANK_METADATA_REPAIR保留，0重复训练，冻结source/config/step不变。root独立复核62source/data/model/pred/CURVES/STAGES、保存推理/双metric，重建全部FIT-only rankmap/完整bank/events exact。9actualV22 rawcontrols全曲线事件预测IDstep exact，六森林和actualT2outer exact；PRE_METRIC_GATE先truth。1011actualuniquejob完成review含controls/refits不是1011算法。禁止重启22144。

rankuniformdirect相对rawuniform完成inner变化'''+repr(direct)+'''，ranksharedTime相对rawshared变化'''+repr(time)+'''，全rankTime选0。rankshareddirectouter对strong'''+repr(outer)+'''仍负。实际变换/硬cells/软函数/latent field/topology全有效；winner对strong0继承，static/learnedterminal相同，不推广、不出ZIP、不扫rank/tau/depth/treecount/seed/sweeps。

最新LATENT_QUANTILE_ORIGIN_PROPOSAL.json是新完整模型提案，完整sampler/check/freeze/训练尚未做；latent_quantile_primitives_v24仅8项数值前置checks已过，LATENT_QUANTILE_PRIMITIVE_GATE记录，未读官方FIT、不是模型。Primary Kozumi/Kobayashi2.1/2.2/3.1已读：p=.5,theta0,tau²8,vExp(mean sigma),rNormal(0,8sigma*v)，边际Laplace(scale2sigma)；v条件GIG(.5,r²/(8sigma),2/sigma)，zero残差Gamma(.5,scale sigma)，sigmaIG(a0+1.5n,b0+sum(v+r²/(16v)))。下一线改变FIT-row latent likelihood和weightedjointsoft leaf/topology，而非只给旧Gaussian bank换median。旧LaplaceNGBoost/measurement已存在，须区分并窄审同构。借鉴现有primitives后完成weighted topology MH/latent scale full sampler、隔离tests、实际Gaussiancontrols，再独立freeze有限并行。root common statuswrite已bounded PermissionError5次50ms重试，alive先创建时间后exe/cmdline，4测试过；下一phase显式复制这两段修复到新common，旧freeze不改。当前无新模型在训，不把正常空闲或提案称训练，也不恢复旧driver。任务继续22点验收，下一短检查落实合理新监督机制。

'''
old=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf8');at=old.find('监督本对话 D:\\AI+钢铁')
if at<0:raise ValueError('Persistent contract')
prompt=prefix+old[at:];(ROOT/'SUPERVISOR.txt').write_text(prompt,encoding='utf8');a=read(ROOT/'AUTOMATION_UPDATE.json');a['prompt']=prompt;write(ROOT/'AUTOMATION_UPDATE.json',a)
print(dict(status='complete_rank_independent_review_no_promotion',actual_total_unique_jobs=total,next_proposal=str(proposal_path),next_training_started=False,rank_direct_inner=direct,rank_Time_inner=time,rank_direct_outer_vs_strong=outer))

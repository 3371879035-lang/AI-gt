"""Record actual role-separated negative evidence and a new posterior mechanism."""
from datetime import datetime,timezone,timedelta
from common import ROOT,read,write,sha,alive

phase=ROOT/'disjoint_origin_v19';review=read(phase/'FEEDBACK_REVIEW.json')
if alive(read(phase/'DRIVER.json')['identity']):raise RuntimeError('Do not finalize running phase')
if not review['all_checks_passed'] or review['completed_unique_jobs']!=50 or len(read(phase/'reviewed_jobs.json')['reviewed'])!=50:raise ValueError('Complete actual independent review required')
findings=[
    'All50 source/data/model/prediction/curve/stage hashes, selected saved inference and metrics independently checked:27inner+23unique blind,0fail. Rejected inner full solves reconstructed FIT-only exactly, with no graph/step/reward change.',
    'Six actual old forest controls reproduce prediction, IDs, selected step and full curves exactly. Actual T2 outer exact; PRE_METRIC_GATE preceded truth.',
    'Actual saved/reconstructed raw-target generator trees independently checked node means against their true sampled generation labels; no T2 residual used in dictionary generation. Actual role IDs, same-A dictionary, same-size unique head budgets and same-E local starting functions checked.',
    'Disjoint vs self estimation completed inner changes +.00716649/+.03981546/-.01481794. This is mixed evidence; truth-role separation alone did not solve transfer.',
    'Disjoint joint sparse solve vs same-role local leaf response improves completed FIT +.06596088/+.05381162/+.09363151 but reduces completed inner -.07309920/-.14234508/-.14309576.',
    'Disjoint local leaf responses are much closer to parent: completed inner changes -.00087559/-.00255828/-.00541727, still negative in every fold.',
    'Independent sparse leaf heads retain97-112 nonzero coefficients in168-180 rules, function changes .0222-.0274 normalized Time, zero clipping and valid numerical LP certificates. These are actual parameter/function movements, not inactive or invalid solvers.',
    'Every nonlinear residual config selects step0 in all three folds; blind outer equality to T2 is inherited zero update, not a learned improvement.',
    'Raw22 disjoint path direct dual is roughly93.25-93.45 FIT and91.95-91.97 inner; blind outer is -3.907214/-3.958455/-4.096549 versus strong actual parents. Weak raw target representation and adverse transfer both remain possible.',
    'Phase winner mean delta versus strongest actual local parent is0 from inherited old forest/T2 predictions; no new candidate or ZIP.',
    'Static/learned9-arm actual replay terminal best values match on all three related worlds. No demonstrated policy uplift; no calibrated noise floor.',
]
review['causal_findings']=findings;write(phase/'FEEDBACK_REVIEW.json',review)
registry=read(ROOT/'PHASES_REVIEWED.json')
entry=dict(phase=str(phase),unique_RESULT_count=50,failed=0,feedback_review_sha256=sha(phase/'FEEDBACK_REVIEW.json'),reviewed_jobs_sha256=sha(phase/'reviewed_jobs.json'))
registry['phases']=[p for p in registry['phases'] if p['phase']!=str(phase)]+[entry]
total=sum(p['unique_RESULT_count'] for p in registry['phases'])
if total!=799:raise ValueError('Unexpected unique-job total')
registry.update(total_actual_unique_jobs=total,total_actual_unique_jobs_reviewed=total);write(ROOT/'PHASES_REVIEWED.json',registry)
old=read(ROOT/'DISJOINT_RULE_ESTIMATION_PROPOSAL.json')
old.update(status='complete_independently_reviewed_not_promoted',completed_counts=dict(inner=27,unique_blind_outer=23,failed=0),
    feedback_review=str(phase/'FEEDBACK_REVIEW.json'),feedback_review_sha256=sha(phase/'FEEDBACK_REVIEW.json'),driver_normal_ended=True,scientific_promotion=False)
write(ROOT/'DISJOINT_RULE_ESTIMATION_PROPOSAL.json',old)
now=datetime.now(timezone(timedelta(hours=8))).isoformat();proposal_path=ROOT/'POSTERIOR_TREE_ORIGIN_PROPOSAL.json'
proposal=dict(status='causal_proposal_not_implemented',implemented=False,engineering_checked=False,independently_frozen=False,training_started=False,
    created=now,mechanism='Posterior topology and function integration via Bayesian additive tree backfitting',
    actual_source=str(phase/'FEEDBACK_REVIEW.json'),actual_source_sha256=sha(phase/'FEEDBACK_REVIEW.json'),
    actual_curves=str(phase/'REPRESENTATIVE_CURVES_REVIEW.json'),evidence=findings,
    hypothesis_not_proven='Point optimization of many residual coefficients repeatedly improves FIT but harms selection, even with separated generator/head labels. Integrating strongly regularized tree topology and leaf uncertainty may reduce reliance on one fitted function. This does not prove uncertainty caused failure, that Bayesian prediction will improve WMAPE, or that residual noise is irreducible.',
    change='Replace a fixed dictionary plus point LP estimate with a sum-of-trees posterior. Each tree is updated against partial FIT residuals excluding its own contribution, with topology MH moves integrating Gaussian leaf parameters, conjugate leaf draws and FIT-only variance updates. Decode a prescribed bank of retained sum-of-tree functions rather than optimize another sparse coefficient vector.',
    primary_sources=[dict(title='Chipman, George and McCulloch: BART',url='https://arxiv.org/abs/0806.3286',
        inspected_equations=[4,5,6,7,8,9,10,11,12,13,14,15,16,17,18],inspected_sections=['2.2 regularization priors','3.1 Bayesian backfitting','3.2 posterior summaries'],
        scope='Borrow method equations; implement local finite sampler from scratch, not full author implementation or imported trained weights')],
    historical_homology=dict(scope='Actual v18/v19 global sparse rule sources and old honest forest; narrow four local research directories plus code/requirements filenames under own D:/AI+钢铁',
        no_text_hit_for=['BART/BayesTree/dbarts/bartpy','Bayesian additive regression trees','tree Metropolis-Hastings/backfitting'],
        related_existing=['Honest conditional median forests','Learned deterministic tree routing','Gaussian/Laplace conditional density and natural-gradient boosting','Fixed path dictionary plus sparse absolute LP'],
        distinction='Backfitting a posterior over additive tree topology and leaf functions, integrating draws; not another frozen forest dictionary or conditional Gaussian density head.',
        not_claimed='No global novelty guarantee. Recheck actual historical implementations before freeze; CDF/ordinal branches and RFM already exist and are rejected as repeat starts.'),
    finite_branches=['Actual T2 and time/dual magnitude strong controls',
        'Time residual moving-tree posterior mean',
        'Same actual retained chain final-function draw control against posterior mean',
        'Time same burn-in state then fixed topology with continued conditional leaf/variance draws',
        'Time posterior predictive Gaussian-mixture median with predetermined decoder',
        'Raw22 independent direct dual posterior mean',
        'Raw22 independent direct dual posterior predictive median'],
    required_mechanism_controls=['Same chain and retained bank for final-draw versus posterior-mean decoder: no decoder-specific FIT optimization or query-dependent draws.',
        'Topology-fixed branch starts from the same actual FIT burn-in state, with identical leaf/variance prior and sampling budget; topology treatment must be explicit.',
        'Posterior median of latent functions is not the median of the posterior predictive mixture; if using predictive median, solve mean(Phi((z-f_s)/sigma_s))=.5 with a numerical check.',
        'Gaussian conditional likelihood targets a mean model; predictive median decoding is an experiment, not a guarantee of conditional-median consistency or WMAPE improvement.'],
    necessary_engineering_checks=['Gaussian integrated-leaf likelihood against analytic/dense Gaussian integral; conjugate conditional mean/variance.',
        'Explicit grow/prune forward and reverse proposal probabilities including boundary/leaf/split availability, tree prior and tiny enumerated detailed-balance checks.',
        'Partial-residual subtraction and update reconstruct the sum-of-trees prediction exactly; real topology/leaf movement and sampler acceptance recorded.',
        'Cut candidates, normalization, target scale/prior calibration, topology proposals and variance draws use FIT only; fixed ignores all selection inputs.',
        'Posterior bank save-load/fresh prediction exact, final-draw/mean use exact same bank and mixture median CDF checks.',
        'Own-fold legal OOF T2 offsets, old Iron exact for Time, direct raw22 ignores NaN parent slots, query/selection labels excluded from all sampler equations.',
        'Observed chain autocorrelation/acceptance/effective sample diagnostics are not a convergence proof; no calibrated noise-floor claim.'],
    constraints=['Single prespecified finite prior/tree/sweep budget, no lambda/treecount/depth/seed/epoch grid to rescue v19.',
        'Use FIT-informed priors only; bounded approximation and non-default compute choices must be disclosed before training.',
        'Own-inner only chooses completed frozen decoder/config states; label-blind outer refit re-learns only on own FIT.',
        'Original689 sealed; repeated dev usage disclosed; official scores excluded from fit/selection/reward/calibration.',
        'Only official training labels/local training code; no external data/weights/API/online model or competitions upload.'],
    external_data_or_weights=False,official_score_used=False,noise_floor_calibrated=False,scientific_promotion=False,new_submission_created=False,
    next_action='Audit full sampler equations/historical homology, implement paired posterior mechanism, test and independently freeze a finite parallel stage. Not currently training.')
write(proposal_path,proposal)
current=read(ROOT/'CURRENT_PHASE.json')
current.update(status='complete_independently_reviewed_not_promoted',updated=now,completed_inner=27,completed_outer=23,failures=0,
    actual_counts_at_handoff=dict(inner=27,unique_blind_outer=23,failed=0),total_actual_unique_jobs_reviewed=total,
    driver_normal_ended=True,completed_review=str(phase/'FEEDBACK_REVIEW.json'),next_origin_real_training_started=False,
    next_independent_origin_proposal=str(proposal_path),next_cause_proposal=str(proposal_path),scientific_promotion=False,new_submission_created=False)
write(ROOT/'CURRENT_PHASE.json',current)
prefix='''最新实测覆盖：disjoint_origin_v19正常完成27inner+23unique blind、0fail，driver16636正常结束，不重启。root独立复核50source/data/model/pred/curve/STAGES哈希、保存推理/指标；所有18new inner完整step1从FIT重建exact，未改graph/step/reward。真实ID角色、same-A字典/等预算、same-E local起点、实际树节点均值确为抽样raw官方标签、LP目标均亲自验证。六旧森林inner全曲线及actualT2outer exact；PRE_METRIC_GATE先truth。799actual unique jobs已review含controls/refits不是799算法。

Disjoint vs self completed inner +.007166/+ .039815/-.014818，混合证据；joint vs same-E local FIT+.065961/+.053812/+.093632而inner-.073099/-.142345/-.143096。局部median更接近父但三个fold仍负；全Time残差step0。真正函数变化.0222-.0274 normalized Time、97-112active/168-180rules、有效LP且floor0，不是solver失败。Raw22 direct outer对strong-3.907214/-3.958455/-4.096549。winner对strong0来自继承，不推广/不出新ZIP，不扫lambda/depth/treecount/seed。static/learned9arm terminal同不宣传policy提升。

最新POSTERIOR_TREE_ORIGIN_PROPOSAL.json仅提案，源码/check/freeze/训练未做。下一轮改为BART借鉴的sum-of-trees posterior backfitting，部分FIT残差除去自身树贡献，树拓扑MH＋积分叶Gaussian likelihood＋条件叶/variance draws，保留函数bank做posterior mean或真正predictive mixture median。primary BART eq4-18和sections2.2/3.1/3.2已读，窄历史未找到同构，不声称全历史首次。CDF/ordinal/RFM历史存在不重开。必须same actual chain final draw vsmean、sameburnin fixedtopology对照，actualT2/forest强控及raw22 independent dual；先正确forward/reverse MH含边界、tiny detailed balance/conjugate/partial residual/mixture CDF/isolation/save-load检查，再独立freeze有限并行。Gaussian均值模型不保证WMAPE/median改善，posterior uncertainty不等于irreducible noise floor，有限chain无收敛保证。没有新模型正在训练，下一次落实有依据的新机制；不是daemon故障，任务仍22点验收，不因无提升结束整体研究。

'''
prior=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf8');at=prior.find('监督本对话 D:\\AI+钢铁')
if at<0:raise ValueError('Persistent contract missing')
prompt=prefix+prior[at:];(ROOT/'SUPERVISOR.txt').write_text(prompt,encoding='utf8')
automation=read(ROOT/'AUTOMATION_UPDATE.json');automation['prompt']=prompt;write(ROOT/'AUTOMATION_UPDATE.json',automation)
print(dict(actual_reviewed_unique_jobs=total,new_disjoint_phase_complete_not_promoted=True,next_posterior_sampler_implemented=False))

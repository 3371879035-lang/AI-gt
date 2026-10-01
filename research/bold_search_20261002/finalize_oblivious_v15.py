"""Close actual reviewed routing evidence; hand off a different supervision."""
from datetime import datetime, timezone, timedelta
from common import ROOT, read, write, sha, alive

phase = ROOT/'oblivious_origin_v15'
driver = read(phase/'DRIVER.json')['identity']
if alive(driver): raise RuntimeError('Do not close a running phase')
review = read(phase/'FEEDBACK_REVIEW.json')
reviewed = read(phase/'reviewed_jobs.json')
if not review['all_checks_passed'] or review['completed_unique_jobs'] != 50 or len(reviewed['reviewed']) != 50:
    raise ValueError('Actual 50 complete independent reviews required')
review['causal_findings'] = [
    'Paired direct tables start with exactly the same functions; learned routing improves outer by 5.0703/5.3058/5.4659 over fixed routing.',
    'Actual routing gradients, selector/threshold motion and normalized choice mass are recorded, not inferred from a changed output alone.',
    'Learned direct still loses 0.5457/0.4975/0.5919 to actual matched strong T2/forest parents; hierarchy also loses in all folds.',
    'Time residual selected epochs are 0/0/4; its nonzero third-fold inner gain fails outer by 0.00360304 to the matched parent.',
    'Later residual checkpoints improve FIT but degrade inner selection. This is a valid negative recipe result, not proof of an irreducible noise floor.',
    'Winner mean against strongest historical controls is -0.00120101335, with two inherited forest controls, not a newly improved routing model.',
    'All static/learned terminal replay best values match; do not claim policy performance gain.',
]
write(phase/'FEEDBACK_REVIEW.json', review)
registry = read(ROOT/'PHASES_REVIEWED.json')
entry = dict(phase=str(phase), unique_RESULT_count=50, failed=0,
             feedback_review_sha256=sha(phase/'FEEDBACK_REVIEW.json'),
             reviewed_jobs_sha256=sha(phase/'reviewed_jobs.json'))
registry['phases'] = [p for p in registry['phases'] if p['phase'] != str(phase)] + [entry]
total = sum(p['unique_RESULT_count'] for p in registry['phases'])
if total != 611: raise ValueError('Unexpected actual reviewed count')
registry.update(total_actual_unique_jobs=total, total_actual_unique_jobs_reviewed=total)
write(ROOT/'PHASES_REVIEWED.json', registry)
now = datetime.now(timezone(timedelta(hours=8))).isoformat()
homology = dict(
    scope='Only D:/AI+钢铁/research files, no protected other workspace access',
    rejected_duplicate_proposals=[
        dict(mechanism='ordinary TabM/BatchEnsemble shared-member learning',
             existing_source='research/bold_search_20261002/snapshot/tabm_model.py',
             source_sha256=sha(ROOT/'snapshot/tabm_model.py'),
             actual_negative_review='research/bold_search_20261002/FEEDBACK_REVIEW.json',
             decision='Already completed; do not reopen the same membership/seed recipe'),
        dict(mechanism='generic Gaussian marginal-evidence learning',
             existing_source='research/bold_search_20261002/legacy_kernel.py',
             source_sha256=sha(ROOT/'legacy_kernel.py'),
             actual_other_source='research/bold_search_20261002/anova_kernel_v3/model.py',
             decision='Already implemented including finite ANOVA/tangent marginal evidence; no rebranding'),
    ],
    new_scoped_query='normalizing.flow|neural.spline|rational.quadratic|conditional.flow|nflows|spline.flow',
    new_scoped_matches_found=False, global_novelty_claim=False,
    distinction='Earlier Student-t/Gaussian kernel likelihoods are symmetric. Learn an invertible conditional distribution shape and decode its median, with affine and shared-shape controls.',
)
write(ROOT/'DISTRIBUTION_ORIGIN_HOMOLOGY.json', homology)
new_path = ROOT/'CONDITIONAL_DISTRIBUTION_ORIGIN_PROPOSAL.json'
proposal = dict(
    status='causal_proposal_not_implemented', implemented=False, engineering_checked=False,
    independently_frozen=False, training_started=False, created=now,
    mechanism='FIT-trained conditional rational-quadratic spline density with median decoding',
    actual_source=str(phase/'FEEDBACK_REVIEW.json'), actual_source_sha256=sha(phase/'FEEDBACK_REVIEW.json'),
    actual_curve_review=str(phase/'REPRESENTATIVE_CURVES_REVIEW.json'),
    evidence=review['causal_findings'],
    change='Change supervision from point-MAE correction to a proper conditional density. Compare symmetric affine noise with shared and feature-conditioned asymmetric shape; decode a deterministic conditional median.',
    primary_sources=[
        dict(title='Neural Spline Flows', url='https://arxiv.org/abs/1906.04032'),
        dict(url='https://arxiv.org/html/1906.04032', inspected_sections=['3.1', 'A.1', 'A.3'],
             complete_numerical_equation_review_before_implementation_required=True),
        dict(url='https://github.com/bayesiains/nsf', role='author equations/implementation reference, no pretrained weights'),
    ],
    hypothesis_not_established='A density model may represent asymmetric residual variation without treating every FIT discrepancy as a point correction. It can still overfit; a better NLL is not a WMAPE improvement.',
    finite_branches=[
        'Actual matched T2/honest forest controls, unchanged.',
        'Time residual affine conditional Gaussian location/scale control.',
        'Time residual shared global spline shape plus conditional affine location/scale.',
        'Time residual fully conditional spline shape, location and scale.',
        'Raw22 independent direct dual affine Gaussian control.',
        'Raw22 independent direct dual conditional spline densities.',
    ],
    representation=dict(
        residual_coordinate='log(FIT true Time / lawful row-excluded FIT parent Time)',
        residual_decode='parent Time * exp(mu(x)+sigma(x)*spline_x(0)) for standard-normal base median zero',
        preserve_residual_Iron=True,
        direct_coordinate='FIT-normalized log target with raw22 features only, no parent inputs',
        density='Use inverse transform plus analytic log Jacobian; target-to-log Jacobian must be handled/documented.',
        spline='Monotone rational-quadratic widths/heights/positive derivatives; identity linear tails and endpoint derivative one.',
        initialization='FIT-only units/scales and identity spline; residual median starts exactly at T2.',
        no_test_prediction_editing=True,
    ),
    historical_homology=homology,
    necessary_engineering_checks=[
        'Identity spline exactly/numerically verified; forward-inverse and endpoint/tail derivatives.',
        'Analytic log Jacobian against autodiff/finite differences and inverse gradient.',
        'Strict positive bin widths/heights/derivatives and finite gradients near knots.',
        'Density numerical normalization on a declared test distribution; median equals conditional CDF 0.5.',
        'Affine zero-shape limit and paired Gaussian likelihood consistency.',
        'FIT-only preprocessing/init, query-label perturbation and fixed-mode selection exclusion.',
        'Direct ignores NaN parent slots; Time residual Iron exact; source-bound saved inference.',
    ],
    diagnostics=['FIT/selection NLL and WMAPE separately', 'Median/location/scale/shape motion',
                 'Minimum scale/bin/derivative saturation and tail fraction',
                 'PIT calibration is diagnostic only, never outer reward or post-hoc calibration'],
    anti_overfit_protocol='Only own-inner chooses completed checkpoint. Freeze graph/config/epoch before label-blind outer refit. Do not select flow complexity from outer; repeated development folds disclosed.',
    no_seed_width_bin_count_epoch_grid=True, external_weights_or_data=False,
    original689_not_exploration_reward=True, official_score_used=False,
    source_tests_freeze_and_training_not_yet_done=True, noise_floor_calibrated=False,
    scientific_promotion=False, new_submission_created=False,
    next_action='Implement the finite affine/shared-shape/conditional-shape controls after exact primary equation review; test and independently freeze, then resource-aware parallel execution.',
)
write(new_path, proposal)
old = read(ROOT/'OBLIVIOUS_ROUTING_ORIGIN_PROPOSAL.json')
old.update(status='complete_independently_reviewed_not_promoted', completed_counts=dict(inner=27, unique_blind_outer=23, failed=0),
           feedback_review=str(phase/'FEEDBACK_REVIEW.json'), feedback_review_sha256=sha(phase/'FEEDBACK_REVIEW.json'),
           driver_normal_ended=True, scientific_promotion=False)
write(ROOT/'OBLIVIOUS_ROUTING_ORIGIN_PROPOSAL.json', old)
current = read(ROOT/'CURRENT_PHASE.json')
current.update(status='complete_independently_reviewed_not_promoted', updated=now,
               actual_counts_at_handoff=dict(inner=27, unique_blind_outer=23, failed=0),
               completed_inner=27, completed_outer=23, failures=0,
               total_actual_unique_jobs_reviewed=total, driver_normal_ended=True,
               completed_review=str(phase/'FEEDBACK_REVIEW.json'),
               next_origin_real_training_started=False, next_independent_origin_proposal=str(new_path),
               next_cause_proposal=str(new_path), scientific_promotion=False, new_submission_created=False)
write(ROOT/'CURRENT_PHASE.json', current)
prefix = '''最新实测覆盖：oblivious_origin_v15已正常完成27inner+23unique blind、0fail，driver32536正常结束，不重启。root独立复核50source/data/model/predhash、saved inference、FIT/inner/双目标outer指标、全部新曲线与实际父子/replay。六历史森林inner及actualT2outer精确、PRE_METRIC_GATE先过23blind hash才metrictruth。当前611actual unique jobs完成review，含controls/refits不是611算法。Learned routing对同初始函数fixed direct outer三折+5.0703/+5.3058/+5.4659，是真实路由收益；仍对强T2/forest-0.545659/-0.497525/-0.591881。Time residual chosen0/0/4，第三折inner小增在outer-0.0036030400；winner含两继承森林，mean对strong-0.00120101335，不能推广或给新ZIP。后段routing/叶确实学习但FIT涨而selection跌；不再扫table count/depth/seed/epoch。static/learned三个terminal相同不宣传policy提升。

最新CONDITIONAL_DISTRIBUTION_ORIGIN_PROPOSAL.json仍仅提案，源码/检查/freeze/训练未做。改变监督为条件密度+确定性median decode，primary Neural Spline Flows的3.1/A.1/A.3与作者repo已查，实现前须完整数值方程审核。有限affine Gaussian控制、共享shape+条件affine、条件RQS shape，以及raw22 direct dual；Time残差log(trueTime/合法OOFparentTime)，预测parentTime*exp(mu+sigma*spline(0))、oldIronexact。形状/scale不等于noise-floor证明，NLL好不保证WMAPE好。先identity/inverse/Jacobian/monotonicity/tails/median-CDF/density normalization/隔离保存加载tests，再独立freeze排队。禁止外部权重/数据和测试反推。历史同构审计发现TabM/shared ensemble与Gaussian边际证据早已做过，已明确拒绝重开，见DISTRIBUTION_ORIGIN_HOMOLOGY；本目录窄查未找到RQS conditional flow，不声称全历史首次。

'''
prior = (ROOT/'SUPERVISOR.txt').read_text(encoding='utf8')
marker = '监督本对话 D:\\AI+钢铁'
at = prior.find(marker)
if at < 0: raise ValueError('Persistent contract missing')
prompt = prefix + prior[at:]
(ROOT/'SUPERVISOR.txt').write_text(prompt, encoding='utf8')
automation = read(ROOT/'AUTOMATION_UPDATE.json'); automation['prompt'] = prompt
write(ROOT/'AUTOMATION_UPDATE.json', automation)
print(dict(reviewed_unique_jobs=total, phase_complete=True, next_origin_implemented=False,
           scientific_promotion=False))

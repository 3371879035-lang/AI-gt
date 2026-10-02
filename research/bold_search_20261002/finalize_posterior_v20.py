"""Register independently reconstructed posterior evidence and a new representation."""
from datetime import datetime, timezone, timedelta
from common import ROOT, read, write, sha, alive

phase = ROOT / 'posterior_origin_v20'
review = read(phase / 'FEEDBACK_REVIEW.json')
if alive(read(phase / 'DRIVER.json')['identity']):
    raise RuntimeError('Running frozen phase cannot be finalized')
if not review['all_checks_passed'] or review['completed_unique_jobs'] != 50:
    raise ValueError('Independent complete artifact review required')
if len(read(phase / 'reviewed_jobs.json')['reviewed']) != 50:
    raise ValueError('All actual jobs must be reviewed')
paired = review['paired_comparisons']
if len(paired) != 3 or any(not p['same_actual_moving_bank_mean_last_median']
                         or not p['same_actual_burnin_fixed_topology'] for p in paired):
    raise ValueError('Actual same-chain and same-burn treatment controls missing')
findings = [
    'Completed27inner+23unique blind,0fail. All50 source/data/model/prediction/curve/STAGES hashes, saved inference and dual-target metrics independently checked.',
    'Nine unique complete inner sampler banks independently reconstructed from FIT-only inputs; full events and draw/burn hashes exact. Decoder controls reuse the same actual bank. Reconstruction did not change graph, completed step or controller reward.',
    'Six actual old forest inner controls reproduce predictions, IDs, selected step and full curves exactly; actual T2 outer exact. PRE_METRIC_GATE preceded metric truth.',
    'Moving-tree posterior mean vs same retained bank final function improves completed inner +.0314678330/+.0935046101/+.1528219556 and completed FIT +.0805825038/+.0816320801/+.0777975037. Integration has a real paired effect, not a new seed or changed exposure.',
    'Moving-tree mean vs same actual burn-in then fixed-topology leaf draws improves completed inner +.0138837055/+.0594665980/+.0370887561. Changing partitions contributes relative to this weaker paired control.',
    'Completed mean still loses to initial same-fold T2 by -.0313418236/-.0338292826/-.0295230879 on inner. Predictive-mixture median vs mean only +.0002658439/+.0002508996/+.0002291576; decoder replacement alone is not a breakthrough.',
    'All four Time posterior branches select completed step0 on all three inner folds. Their outer equality to T2 is an inherited zero update, not learned improvement. The strongest phase winner is also inherited and its mean delta versus actual strongest local parent is0.',
    'Raw22 independent dual posterior mean has FIT96.03469/95.72581/95.81082 and inner94.96951/95.13099/95.18137; selected blind outer loses -1.108877/-1.100764/-1.132958 versus actual strong parents. FIT and inner are both below strong-parent predictions, so the failure is not established to be only overfitting.',
    'Time chains actually accept4200/4274/4368 topology moves, with2131/2169/2215 grows and2069/2105/2153 prunes; function and leaf parameters move. Partial-sum numerical gaps remain tiny; no inference floor clips. This is not an inactive sampler or solver error.',
    'Finite64-draw banks, grow/prune-only truncated priors and related dev worlds are explicit limitations. Acceptance, function standard deviation and lag1 do not prove chain convergence or irreducible noise floor.',
    'Static and learned nine-arm replay terminal best values match in every actual related world; no demonstrated policy uplift. Dev folds have been reused. Original689 remains excluded from exploration and no official score entered fit/selection/reward.',
    'Do not promote this phase or produce a new submission ZIP. Change representation rather than sweep tree count, depth, sweeps, seed or prior knobs of the failed hard-tree recipe.',
]
review.update(causal_findings=findings, promotion_requires_root_interpretation=False,
              root_interpretation_complete=True, scientific_promotion=False)
write(phase / 'FEEDBACK_REVIEW.json', review)
registry = read(ROOT / 'PHASES_REVIEWED.json')
entry = dict(phase=str(phase), unique_RESULT_count=50, failed=0,
             feedback_review_sha256=sha(phase / 'FEEDBACK_REVIEW.json'),
             reviewed_jobs_sha256=sha(phase / 'reviewed_jobs.json'))
registry['phases'] = [p for p in registry['phases'] if p['phase'] != str(phase)] + [entry]
total = sum(p['unique_RESULT_count'] for p in registry['phases'])
if total != 849:
    raise ValueError('Unexpected actual unique-job total')
registry.update(total_actual_unique_jobs=total, total_actual_unique_jobs_reviewed=total)
write(ROOT / 'PHASES_REVIEWED.json', registry)
old = read(ROOT / 'POSTERIOR_TREE_ORIGIN_PROPOSAL.json')
old.update(status='complete_independently_reviewed_not_promoted',
           completed_counts=dict(inner=27, unique_blind_outer=23, failed=0),
           feedback_review=str(phase / 'FEEDBACK_REVIEW.json'),
           feedback_review_sha256=sha(phase / 'FEEDBACK_REVIEW.json'),
           driver_normal_ended=True, scientific_promotion=False,
           next_action='Change function representation; no hard-tree parameter sweep.')
write(ROOT / 'POSTERIOR_TREE_ORIGIN_PROPOSAL.json', old)
now = datetime.now(timezone(timedelta(hours=8))).isoformat()
proposal_path = ROOT / 'SOFT_POSTERIOR_ORIGIN_PROPOSAL.json'
related = ROOT / 'oblivious_tables_v15/model.py'
homology = dict(
    scope='Narrow search of own four research directories and actual V15 deterministic NODE-style source, plus actual V20 posterior source.',
    search_no_hits=['soft.?bart', 'SBART', 'soft Bayesian', 'sigmoid.*posterior', 'posterior.*sigmoid'],
    related_source=str(related), related_source_sha256=sha(related),
    actual_posterior_source=str(phase / 'snapshot/posterior_model.py'),
    actual_posterior_source_sha256=sha(phase / 'snapshot/posterior_model.py'),
    related_existing='V15 uses entmax field selectors and binary entmax gates in oblivious tables optimized by point FIT gradients. Historical neural gates and forests already exist.',
    distinction='Probabilistic logistic path mass in non-oblivious posterior trees; dense correlated joint Gaussian leaf integration and draws inside topology backfitting. Not merely adding a sigmoid to NODE or rescaling a final prediction.',
    not_claimed='Not global novelty, full author SBART, theorem conditions, convergence or a guarantee of WMAPE improvement.')
write(ROOT / 'SOFT_POSTERIOR_HOMOLOGY.json', homology)
proposal = dict(
    status='causal_proposal_not_implemented', implemented=False, engineering_checked=False,
    independently_frozen=False, training_started=False, created=now,
    mechanism='Smooth probabilistic tree representation with correlated joint leaf posterior',
    actual_source=str(phase / 'FEEDBACK_REVIEW.json'),
    actual_source_sha256=sha(phase / 'FEEDBACK_REVIEW.json'),
    actual_curves=str(phase / 'REPRESENTATIVE_CURVES_REVIEW.json'), evidence=findings,
    hypothesis_not_proven='Posterior averaging and moving partitions outperform their paired controls but still fail against T2; independent hard-tree models also fail on FIT. Smooth leaf influence across regions may better express continuous target relations. This does not prove hard boundaries caused the failure or that longer chains or soft trees will solve it.',
    change='Replace one-hot hard leaf assignments with products of logistic branch probabilities. Overlapping leaf design columns require a joint correlated Gaussian leaf posterior, marginal likelihood and conditional joint draw; old independent scalar hard-leaf integrals are invalid here.',
    primary_sources=[dict(title='Linero and Yang: Bayesian Regression Tree Ensembles that Adapt to Smoothness and Sparsity',
        url='https://arxiv.org/abs/1707.09461', inspected_sections=['2.1 soft paths and eq2', '2.3 bandwidth prior', '2.5 Algorithm1', 'Supplement S.1 joint Gaussian leaf marginal and bandwidth MH'],
        scope='Borrow equations; local finite implementation from scratch, no external training data or weights. Do not transplant typeset/OCR precision expressions without dense Gaussian checks.')],
    declared_equations=dict(
        left_mass='sigmoid((cut - raw_x)/(tau * FIT_feature_scale)); path mass is product of left/right probabilities; sum of leaf masses is1.',
        posterior_precision='A = I / leaf_prior_variance + W.T @ W / sigma2; V = inv(A); m = V @ W.T @ partial_residual / sigma2.',
        marginal='partial_residual ~ N(0, sigma2*I + leaf_prior_variance*W@W.T); determinant lemma and Woodbury in leaf dimension.',
        bandwidth_update='log(tau_new)=log(tau)+Uniform(-1,1); Exp(mean=.1) prior in FIT-affine scaled coordinates; log acceptance includes log(tau_new/tau) proposal Jacobian.'),
    finite_branches=['Actual T2 and forest time/dual strong controls',
        'Actual V20 hard posterior mean control',
        'Same topology prior/budget, soft Time posterior mean with prespecified fixed tau=.1',
        'Soft Time posterior mean with FIT-only per-tree bandwidth MH under prespecified prior',
        'Same actual learned-bandwidth bank last-draw decoder control',
        'Same actual learned-bandwidth bank predictive-mixture median',
        'Raw22 independent direct dual soft posterior mean'],
    required_mechanism_controls=[
        'Actual V20 hard control must reproduce full events, retained bank, selected step and predictions exactly; do not replace it with a new run loosely called BART.',
        'Fixed and learned bandwidth use identical declared topology priors, supported cuts, leaf and variance priors, initial gate width and total sweep budgets; accepted tau movement separately reported.',
        'Soft route uses FIT-only affine scale while cut locations remain in raw coordinates, avoiding an unpaired quantile-transform treatment.',
        'Topology feasibility may retain FIT hard-cell min-support/depth truncation as a declared structural prior; it is not the effective soft observation support and does not assert full SBART prior.',
        'Last draw/mean/mixture median share one actual retained bank; no decoder-specific sampling, optimization or query-adaptive bank.'],
    necessary_engineering_checks=[
        'Leaf path mass sums1, probabilities finite, large/small bandwidth limits and hard routing equivalence away from exact cut boundaries.',
        'Joint Gaussian integrated likelihood and posterior mean/covariance match dense Gaussian observation-space calculations and analytic tiny cases; Cholesky draw covariance correct.',
        'Zero-bandwidth hard-design joint marginal equals actual scalar hard-leaf marginal; correlated off-diagonal terms are retained for soft W.',
        'Grow/prune boundary/reverse probabilities and bandwidth log-walk proposal Jacobian satisfy tiny detailed-balance checks for the declared prior.',
        'Actual topology, leaf and tau movement recorded; partial sum invariant and finite likelihood valid; numerical failure preserved as implementation failure.',
        'FIT-only scale/cuts/prior/posterior; fixed ignores selection; query/selection label and query feature perturbations do not change trained sampler state.',
        'Saved posterior bank inference exact, predictive median CDF checked, legal OOF offset and oldIron exact, raw22 direct ignores NaN parent slots.'],
    constraints=['One prespecified finite prior and compute budget, no failed hard-tree treecount/depth/sweeps/seed grid.',
        'Own inner chooses only complete frozen graph/decoder states, then independently frozen label-blind outer refit; original689 excluded.',
        'Repeated dev folds, related replay worlds, uncalibrated noise floor and finite-chain/no author-theorem claims remain explicit.',
        'Only official FIT data and locally trained models; no external pretrained model, paid API, online inference, test-label inversion or automatic upload.'],
    external_data_or_weights=False, official_score_used=False, noise_floor_calibrated=False,
    scientific_promotion=False, new_submission_created=False,
    historical_homology=str(ROOT / 'SOFT_POSTERIOR_HOMOLOGY.json'),
    next_action='Verify equations and historical mechanism, implement coupled soft posterior, engineering-test and independently freeze a finite parallel stage. Not currently training.')
write(proposal_path, proposal)
current = read(ROOT / 'CURRENT_PHASE.json')
current.update(status='complete_independently_reviewed_not_promoted', updated=now,
    completed_inner=27, completed_outer=23, failures=0,
    actual_counts_at_handoff=dict(inner=27, unique_blind_outer=23, failed=0),
    total_actual_unique_jobs_reviewed=total, driver_normal_ended=True,
    completed_review=str(phase / 'FEEDBACK_REVIEW.json'), next_origin_real_training_started=False,
    next_independent_origin_proposal=str(proposal_path), next_cause_proposal=str(proposal_path),
    scientific_promotion=False, new_submission_created=False)
write(ROOT / 'CURRENT_PHASE.json', current)
prefix = '''最新实测覆盖：posterior_origin_v20正常完成27inner+23unique blind、0fail，driver17444正常结束不重启。root独立复核50source/data/model/pred/curve/STAGES哈希、保存推理/双目标metric，并从FIT重建9独立完整chain bank/events exact；同链mean/last/mixture median bank全同、fixed同实际burnstate exact。六旧森林inner/fullCURVES和actualT2outer exact；PRE_METRIC_GATE先truth。849actual unique jobs已review含controls/refits不是849算法。

Time mean对同chain last completed inner+.031468/+.093505/+.152822，对sameburn fixed topology+.013884/+.059467/+.037089，是真实积分与拓扑收益；仍对initialT2-.031342/-.033829/-.029523。mixture median只比mean约+.00023-.00027；全Time分支step0。Raw22 dual FIT95.73-96.03/inner94.97-95.18，outer对strong-1.108877/-1.100764/-1.132958，不只是已证明过拟合。实际4200/4274/4368 topology接受、参数函数更新，非inactive/solver错误。有限chain不证明收敛或noise-floor。winner对strong0继承旧父、不推广、不出新ZIP、不扫hard树count/depth/sweeps/prior/seed。static/learned9arm terminal同不宣传policy提升。

最新SOFT_POSTERIOR_ORIGIN_PROPOSAL.json尚仅提案，源码/check/freeze/训练未做。改函数表示为logistic路径概率乘积的平滑soft树，联合相关Gaussian叶后验/积分likelihood/draw，不能沿用hard leaf独立积分。primary Linero/Yang SBART eq2/Algorithm1/S.1已读；先dense Gaussian正确precision核对及hard limit、概率mass、grow/prune和bandwidth MH Jacobian、FIT/query隔离/save-load检查，再独立freeze。固定tau=.1与FIT-only学习tau配对，samebank mean/last/predictivemedian，raw22 independent dual，actualV20 hard/强T2forest controls。FIT affine scale只来自FIT；明确不是作者完整SBART/收敛保证；soft平滑有效仍是假说。V15已有deterministic entmax NODE gates，不能冒首创，实际source/homology留证。当前无新模型在训，正常完成不是daemon故障；下一半小时落实合理新表示，仍22点验收。

'''
prior = (ROOT / 'SUPERVISOR.txt').read_text(encoding='utf8')
at = prior.find('监督本对话 D:\\AI+钢铁')
if at < 0:
    raise ValueError('Persistent contract missing')
prompt = prefix + prior[at:]
(ROOT / 'SUPERVISOR.txt').write_text(prompt, encoding='utf8')
automation = read(ROOT / 'AUTOMATION_UPDATE.json')
automation['prompt'] = prompt
write(ROOT / 'AUTOMATION_UPDATE.json', automation)
print(dict(actual_reviewed_unique_jobs=total, posterior_phase_complete_not_promoted=True,
           next_soft_posterior_implemented=False))

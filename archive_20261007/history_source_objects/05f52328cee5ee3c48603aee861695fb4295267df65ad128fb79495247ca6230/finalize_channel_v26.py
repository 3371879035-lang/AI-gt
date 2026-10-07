"""Record a completely audited negative normalization experiment and new risk hypothesis."""
from datetime import datetime
from common import ROOT, read, write, sha, alive


def main():
    phase = ROOT / 'channel_origin_v26'
    review = read(phase / 'FEEDBACK_REVIEW.json')
    if not read(phase / 'AUDIT_COMPLETED.json')['complete']:
        raise ValueError('Independent full-FIT audit required')
    if not review['all_checks_passed'] or review['completed_unique_jobs'] != 74:
        raise ValueError('All 74 real artifacts must be checked')
    for name in ('DRIVER.json', 'AUDIT_DRIVER.json'):
        record = read(phase / name)
        if alive(record['identity']):
            raise RuntimeError('Own completed driver/audit still running')
    curves = read(phase / 'REPRESENTATIVE_CURVES_REVIEW.json')
    trajectories = curves['all_new_neural_curves']
    if len(trajectories) != 60 or not all(
            r['complete_FIT_trajectory_exact'] and r['network_state_exact'] for r in trajectories):
        raise ValueError('Every old/new neural FIT trajectory must be rebuilt exactly')
    new = [r for r in trajectories if r['config'].startswith('N_')]
    floor_max = max(c['floor_fraction'] for r in new for c in r['curves'])
    if not all(c['normalization']['all_buffers_from_FIT'] and
               not c['normalization']['query_statistics_used'] for r in new for c in r['curves']):
        raise ValueError('Calibration boundary')
    findings = [
        'All74 artifacts source/data/model/pred/curve/event hashes and saved inference/dual metrics independently checked. All60 old-LN/new-channel inner and blind-outer neural trajectories and final tensors rebuilt exactly from FIT; no reselection or reward changes.',
        'Same actual linear/affine initialization and120 FIT exposures; new buffers have independent initial/masked stream statistics. FIT recalibration did not update optimized parameters. Query groups/labels never update statistics.',
        'All nine new Time recipes/folds select step0. At120 exposures FIT97.04-97.68 while own-inner95.52-95.85. Actual gradients/masks/functions move; failure is not an inactive optimizer or absent statistics.',
        'Uniform channel Time completed inner below actual LN by.35534/.44018/.68515; sparse processing by.16680/.00914/.12466. Extra attentive-channel normalization further lowers sparse Time by.17175/.27326/.02469. No evidence supports rescuing this recipe by normalization/seed/epoch sweeps.',
        'Uniform channel direct FIT97.68-97.80 versus actual LN94.92-95.19, but completed inner93.83-93.97 versus LN94.06-94.25. Training-fit improvement fails to transfer; it is not a submission gain.',
        'Sparse channel direct completed inner around87.3-87.9, below paired LN by3.91-4.67; frozen outer below strong T2/forest by7.32-8.64. More fitting power is not sufficient and a sparse selector alone has not helped this starting model.',
        'Population-statistics variances differ across initial/masked streams; sparse masks retain roughly1.85-2.43 fields in processing-only and3.37-3.72 with attentive channels. These are descriptive mechanism diagnostics, not proof of irrelevant fields or a causal explanation of score loss.',
        'All new channel point floor fractions are zero. Old-LN controls can have small nonzero floor fractions; do not incorrectly report all models as unclipped.',
        'The stage winner negative mean-.0813147950 inherits the old V25 dev0 sparse selection reversal. Other folds inherit strong or zero-T2 functions. Do not attribute an inherited winner or zero correction to newly learned V26 gain.',
        'Own-fold Bayesian feedback really selects remaining structural combinations in four waves. Static/learned observed-tree replay has the same terminal value in all three folds; finite grammar exhaustion is not learned stopping or demonstrated policy gain.',
        'Historical FIT feature-completion/pretraining actually exists in evening task_context_v13. Do not reopen generic feature-pretraining under another name without a different mechanism/control and evidence.',
        'Next change the supervised input/target neighborhood: same-FIT pair interpolation with an explicit residual-risk adaptation at actual T2 starting functions and paired independent direct origin. This is a new testable hypothesis, not a proven remedy or full Dream-RSI/RRSI implementation.',
        'Development folds reused; original689 remains sealed from exploration; official score absent from risk/epoch/policy/calibration. Noise-floor not calibrated and related historical views are explicit.'
    ]
    review.update(root_interpretation_complete=True, promotion_requires_root_interpretation=False,
                  causal_findings=findings, new_channel_floor_fraction_max=floor_max,
                  scientific_promotion=False, new_submission_created=False)
    write(phase / 'FEEDBACK_REVIEW.json', review)
    curves.update(root_interpretation_complete=True,
                  root_read_scope='All actual new inner checkpoint summaries/gradient/statistics and complete paired metrics; audit rebuilt all60 full old/new inner/outer states.',
                  causal_findings=findings, new_channel_floor_fraction_max=floor_max)
    write(phase / 'REPRESENTATIVE_CURVES_REVIEW.json', curves)

    registry = read(ROOT / 'PHASES_REVIEWED.json')
    entry = dict(phase=str(phase), unique_RESULT_count=74, failed=0,
                 feedback_review_sha256=sha(phase / 'FEEDBACK_REVIEW.json'),
                 reviewed_jobs_sha256=sha(phase / 'reviewed_jobs.json'))
    registry['phases'] = [x for x in registry['phases'] if x['phase'] != str(phase)] + [entry]
    total = sum(x['unique_RESULT_count'] for x in registry['phases'])
    if total != 1203:
        raise ValueError('Actual unique count drift')
    registry.update(total_actual_unique_jobs=total, total_actual_unique_jobs_reviewed=total)
    write(ROOT / 'PHASES_REVIEWED.json', registry)
    old = read(ROOT / 'CHANNEL_NORMALIZATION_ORIGIN_PROPOSAL.json')
    old.update(status='complete_independently_reviewed_not_promoted',
               completed_counts=dict(inner=39, unique_blind_outer=35, failed=0),
               feedback_review=str(phase / 'FEEDBACK_REVIEW.json'),
               feedback_review_sha256=sha(phase / 'FEEDBACK_REVIEW.json'),
               driver_normal_ended=True, scientific_promotion=False,
               next_action='Change training risk/target neighborhood, not channel-statistics, sparse width, seed or epoch tuning.')
    write(ROOT / 'CHANNEL_NORMALIZATION_ORIGIN_PROPOSAL.json', old)

    historical = ROOT.parent / 'evening_dream_20261001'
    pretrain_source = historical / 'task_context_v13/task_context_model.py'
    pretrain_review = historical / 'TASK_CONTEXT_REVIEW.json'
    warm_source = ROOT / 'function_preserving_v12/model.py'
    homology = dict(
        scope='Narrow own bold/afternoon/evening/overnight_20261001 research sources and existing overnight_20260930; not a global novelty claim.',
        inspected_terms=['mixup', 'vicinal', 'convex label/target interpolation', 'feature-pretraining'],
        implemented_pair_interpolation_source_found=False,
        prior_mixup_declined_without_experiment=str(ROOT / 'CHANNEL_NORMALIZATION_ORIGIN_PROPOSAL.json'),
        prior_feature_pretraining=dict(source=str(pretrain_source), source_sha256=sha(pretrain_source),
                                      review=str(pretrain_review), review_sha256=sha(pretrain_review),
                                      actual_mechanism='Held-field prediction in FIT-only context episodes, joint/pretrain/none schedules, 100 extra pretrain exposures.',
                                      decision='Decline a generic repeat of feature completion/pretraining; this does not prove every different pretraining architecture fails.'),
        prior_parameter_neighborhood_risk='V13 SAM/V14 ASAM modify parameter-space risk, not training input/target interpolation. Both already negative versus strong controls.',
        prior_actual_T2_start=dict(source=str(warm_source), source_sha256=sha(warm_source),
                                  capsule_gate=str(ROOT / 'function_origin_v12/CAPSULE_GATE.json'),
                                  capsule_gate_sha256=sha(ROOT / 'function_origin_v12/CAPSULE_GATE.json'),
                                  formula='Actual seven networks, immutable own-FIT reference, round10 Product upstream correction; old Iron preserved.',
                                  FIT_parent_in_sample_not_OOF=True),
        novelty_scope='Changed supervised vicinal-risk equation, not claiming new original mixup algorithm or first use in all project history.')
    write(ROOT / 'PAIR_INTERPOLATION_HOMOLOGY.json', homology)
    proposal = dict(
        status='causal_proposal_not_implemented', implemented=False, engineering_checked=False,
        independently_frozen=False, training_started=False,
        created=datetime.now().astimezone().isoformat(),
        mechanism='FIT-only categorical-compatible feature/target pair interpolation with actual-function T2 delta risk and independent direct control',
        actual_source=str(phase / 'FEEDBACK_REVIEW.json'),
        actual_source_sha256=sha(phase / 'FEEDBACK_REVIEW.json'),
        actual_pre_metric_gate_sha256=sha(phase / 'PRE_METRIC_GATE.json'), evidence=findings,
        historical_homology=homology,
        primary_sources=[dict(title='mixup: Beyond Empirical Risk Minimization', url='https://arxiv.org/pdf/1710.09412',
                              inspected=['Section2 eq1-3 and convex feature/target interpolation', 'Beta(alpha,alpha) with alpha1 fixed uniform', 'single minibatch pairing via independent shuffle'],
                              scope='Borrow FIT-only interpolation principle. Original-unit regression MAE, category-compatible partner selection and delta-risk are declared adaptations; no pretrained weights or author accuracy claims.')],
        hypothesis_not_proven='Channel normalization increases FIT fit without improving inner, and actual T2 continuation also overfits under ordinary risk. A fixed input/target neighborhood may discourage harmful deviations away from measured FIT points. Convex interpolation may also impose a false bias; benefit is not assumed.',
        declared_protocol=dict(
            pairing='Only own-FIT official22 feature rows. Random partners from the same spout_no category using FIT features only. No selection/query/outer rows, labels, IDs, official receipts or unobserved targets in partner construction.',
            synthetic_examples='Virtual training pairs derived exclusively from official FIT data, not observed furnace events or additional external data. Convex combinations need not preserve all physical feature constraints; no claim of valid real-world generated labels.',
            equation='x_lambda=lambda*x_i+(1-lambda)*x_j, lambda~Uniform(0,1) (fixed alpha1); for direct dual targets use y_lambda=lambda*y_i+(1-lambda)*y_j with FIT-only target units.',
            T2_adaptation='Let b_i be actual same-FIT starting T2 Time, r_i=y_i-b_i, and g_theta(x) the learnable seven-network Time delta against the immutable same-FIT references. Train MAE(g_theta(x_lambda),lambda*r_i+(1-lambda)*r_j)/FITmeanTime. This is residual-map mixup, NOT evaluation of the full frozen T2 baseline at virtual x_lambda. Never substitute interpolated parent rows for a callable T2 function and claim exact total-function mixup.',
            prediction='For real query rows, keep the full actual restored T2 formula/round10 Product correction and old Iron. Zero delta must exactly reproduce actual T2. Each expert recomputes its product features AFTER raw interpolation and its frozen FIT affine scale; never interpolate the products instead.',
            teacher_boundary='Warm topology uses only audited same-FIT checkpoints and frozen same-FIT references, explicitly in-sample own-FIT parent, not OOF. Independent direct raw22 ignores parent NaN slots. Do not use full-deployment T2 in a fold.',
            matched_origins=['actual V12 ordinary-risk continue control and fixed-budget pair-interpolation continue',
                            'actual V12 ordinary-risk field-expand control and fixed-budget pair-interpolation expand',
                            'actual V25 raw22 uniform-GLU independent dual ordinary control and pair-interpolation direct'],
            equal_budget='Per-origin identical actual initialization, optimizer, FIT batch/update count and capacity. Warm budget16 macroepochs, cold budget120 FIT exposures from actual respective ancestors. Separate pair RNG must not change old ordinary-control order. No alpha, width, depth, seed or epoch grid.',
            endpoint_control='lambda1 reproduces the original FIT objective and its parameter gradients; identity pairing has the same property. Endpoint/no-interpolation control prevents an RNG/order/update-count change being called mixup benefit.',
            comparisons='Actual samefold strong T2/forest plus exact complete ordinary-parent trajectories, not previous official scores or C063 test CSV. FIT/inner genuine interpolation-risk improvement must survive own-inner graph/completed checkpoint freeze then label-blind outer refit.',
            selection='Own-inner selects completed checkpoints only, no blend grid. Keep previous own-fold checkpoint sets. Outer/official/original689 absent from controller/risk/epoch selection.',
            model_feedback='Finite Bayesian model uses real ownfold risk feedback to order unobserved origin/risk combinations; new limited grammar and observed-tree replay only. Exhaustion is not learned stopping; no claim of full source self-research or policy uplift.',
            tests=['Convex target/feature coefficients, category preservation and FIT-only row roles',
                   'lambda1/identity objective and gradient exactly match ordinary exposure',
                   'Products recomputed after mixing with affine FIT scales; analytic nonlinear counterexample',
                   'Seven-network delta-zero and restored rounded T2/oldIron exact',
                   'Frozen references unchanged; only trained FIT experts move',
                   'FIT/query label and grouping isolation; fixed ignores selection',
                   'Save/load, real exact V12/V25 full ordinary-control trajectories and strong controls'],
            stop_failed_recipe='If this actual neighborhood recipe is negative, change mechanism; do not tune alpha/epochs or extend chains merely to rescue it.'),
        scientific_promotion=False, new_submission_created=False, external_data_or_weights=False,
        official_score_used=False, original689_used=False, RL_used=False, noise_floor_calibrated=False,
        next_action='Implement supervised pair-interpolation equation and actual ordinary controls; meaningful numerical/isolation checks, independently freeze a finite multi-origin phase. Source/tests/freeze/training not yet done.')
    next_path = ROOT / 'PAIR_INTERPOLATION_ORIGIN_PROPOSAL.json'
    write(next_path, proposal)
    current = read(ROOT / 'CURRENT_PHASE.json')
    current.update(status='complete_independently_reviewed_not_promoted', driver_normal_ended=True,
                   driver_ended=True, completed_inner=39, completed_outer=35, failures=0,
                   total_actual_unique_jobs_reviewed=1203, independent_new_phase_review_complete=True,
                   next_cause_proposal=str(next_path), next_independent_origin_proposal=str(next_path),
                   next_origin_real_training_started=False,
                   actual_counts_at_handoff=dict(inner=39, unique_blind_outer=35, failed=0),
                   completed_review=str(phase / 'FEEDBACK_REVIEW.json'),
                   completed_review_sha256=sha(phase / 'FEEDBACK_REVIEW.json'),
                   updated=datetime.now().astimezone().isoformat())
    write(ROOT / 'CURRENT_PHASE.json', current)
    prefix = '''最新实测覆盖：channel_origin_v26正常完成39inner+35unique blind、0fail，driver17648及audit19920正常结束不重启。root复核74source/data/model/pred/CURVES/STAGES hash、保存推理/双metric，并独立重建60old-LN/new-channel inner/outer完整FIT轨迹及最终tensors exact。12actualV25控制full曲线/events/pred/ID/epoch exact，六历史森林fullcurves及actualT2outer exact；PRE_METRIC_GATE先truth。当前1203actualuniquejob已review含controls/refits，不是1203算法。

全部newTime三fold选0，full120 FIT97.04-97.68/inner95.52-95.85。Uniformchannel Time比actualLN completed inner低.355/.440/.685；sparseprocessing低.167/.009/.125，extraattentive再低.172/.273/.025。Uniformdirect FIT97.68-97.80但inner93.83-93.97；sparsedirect outer对strong低7.32-8.64。实际梯度/mask/参数/statistics皆更新，19/16独立streambuffers仅来自FIT；allnewfloor0（旧LN小量floor不泛称0）。winner mean-.0813147950继承旧V25 dev0，不是V26 gain；static/learned三个terminal相同。拒绝promotion/newZIP，禁止扫norm/entropy/width/depth/seed/epoch。

最新PAIR_INTERPOLATION_ORIGIN_PROPOSAL.json仅提案，源码/check/freeze/训练未做。Primary mixup Section2 convex input/target/Beta已读，alpha1固定。窄历史同构审计未找到实现，但evening task_context_v13确有FIT feature-completion/pretrain，禁止换名重开。下一改变监督邻域：same-spout_no ownFIT pairs，raw22 convex interpolation和original-unit targets；actualsameFIT T2继续/扩展起点训练delta residual risk，与actual普通risk配对，raw22 uniformGLU独立dual配对。warm b_i是in-sample ownFIT明确不是OOF；r_i=y_i-b_i在FIT内混合，gtheta是对冻结7reference的delta，不能把插值parent冒称在虚拟x处求完整T2函数。真实query仍完整restored七网络/round10Product公式、旧Ironexact。先lambda1/identity objective-gradient、category/rowroles、rawmix后重算product、reference frozen、query隔离/save-load和actual旧完整轨迹工程checks再独立freeze有限并行。不扫alpha/seed/epoch、不保证合成pair真实冶金可行/收益。当前无新模型在训，正常结束非故障，下次落实有依据的新风险机制，仍22点验收。

'''
    previous = (ROOT / 'SUPERVISOR.txt').read_text(encoding='utf8')
    at = previous.find('监督本对话 D:\\AI+钢铁')
    if at < 0:
        raise ValueError('Persistent task contract missing')
    prompt = prefix + previous[at:]
    (ROOT / 'SUPERVISOR.txt').write_text(prompt, encoding='utf8')
    automation = read(ROOT / 'AUTOMATION_UPDATE.json')
    automation['prompt'] = prompt
    write(ROOT / 'AUTOMATION_UPDATE.json', automation)
    publisher = (ROOT / 'publish.py').read_text(encoding='utf8')
    anchor = "'CHANNEL_NORMALIZATION_ORIGIN_PROPOSAL.json'}"
    if anchor in publisher:
        publisher = publisher.replace(anchor, "'CHANNEL_NORMALIZATION_ORIGIN_PROPOSAL.json','PAIR_INTERPOLATION_ORIGIN_PROPOSAL.json','PAIR_INTERPOLATION_HOMOLOGY.json'}")
        (ROOT / 'publish.py').write_text(publisher, encoding='utf8')
    elif "'PAIR_INTERPOLATION_ORIGIN_PROPOSAL.json'" not in publisher:
        raise ValueError('Scoped publication schema changed')
    print(dict(status='complete_independent_review_not_promoted', actual_total_unique_jobs=1203,
               next_proposal=str(next_path), next_training_started=False))


if __name__ == '__main__':
    main()

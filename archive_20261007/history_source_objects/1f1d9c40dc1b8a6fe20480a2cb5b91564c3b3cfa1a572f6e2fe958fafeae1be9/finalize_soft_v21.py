"""Bind complete soft evidence to a different cross-tree selection hypothesis."""
from datetime import datetime, timezone, timedelta
import importlib
import pickle
import sys
import numpy as np
from common import ROOT, read, write, sha, alive
phase = ROOT/'soft_origin_v21'; review = read(phase/'FEEDBACK_REVIEW.json')
if alive(read(phase/'DRIVER.json')['identity']): raise RuntimeError('Frozen phase still running')
if not review['all_checks_passed'] or review['completed_unique_jobs'] != 50 or len(read(phase/'reviewed_jobs.json')['reviewed']) != 50:
    raise ValueError('Complete independent actual review required')
if any(not p['same_actual_adaptive_bank_mean_last_median'] or not p['same_actual_fixed_width_burn_state'] for p in review['paired_comparisons']):
    raise ValueError('Actual paired treatment identities required')
sys.path.insert(0, str(phase/'snapshot')); soft = importlib.import_module('soft_model'); hard = importlib.import_module('posterior_model')
split_rows = []
for fold in ('dev0','dev1','dev2'):
    out = phase/'results'/f'inner_S_direct_adaptive_{fold}'; r = read(out/'RESULT.json')
    if sha(out/'model.pkl') != r['model_sha256']: raise ValueError('Diagnostic model identity changed')
    m = pickle.loads((out/'model.pkl').read_bytes())
    for j, c in enumerate(m.chains):
        counts = np.zeros(22, dtype=int)
        for trees, _, _ in c.draws:
            for t in trees:
                for _, node in hard.traverse(t):
                    if node is not None: counts[c.cuts[node[0]][0]] += 1
        p = counts/counts.sum(); present = p > 0
        split_rows.append(dict(fold=fold, target=j, actual_source_job=r['id'], model_sha256=r['model_sha256'],
            actual_data_sha256=r['data_sha256'], actual_bank_sha256=c.bank_sha256, active_features=int(present.sum()),
            normalized_split_entropy=float(-(p[present]*np.log(p[present])).sum()/np.log(22)),
            top4_fraction=float(np.sort(p)[-4:].sum()), total_split_visits=int(counts.sum()),
            no_feature_ID_counts_or_model_weights_copied=True))
diagnostic = ROOT/'FIT_SPLIT_USAGE_DIAGNOSTIC.json'
write(diagnostic, dict(status='actual_FIT_trained_bank_structural_diagnostic', rows=split_rows,
    source_sha256=sha(phase/'snapshot/soft_model.py'), only_actual_retained_topologies_used=True,
    not_proof_irrelevant_features_cause_error=True, not_variable_importance_estimate=True,
    query_or_official_labels_used=False, related_banks_not_independent_observations=True))
findings = [
    'Completed27inner+23unique blind,0fail. All50 source/data/model/pred/curve/STAGES hashes, selected inference and dual-target metrics independently checked. Complete FIT-only sampler states reconstructed exactly without changing selection or rewards.',
    'Three actual V20 hard controls reproduce full events/curves/predictions/IDs/steps exactly. Six old forest controls exact and actual T2 outer exact; PRE_METRIC_GATE preceded truth.',
    'Fixed-width soft Time improves completed inner versus actual hard mean +.0340976410/+.0255180773/+.0279935781. Adaptive soft Time also improves against hard +.0194612111/+.0226243385/+.0184907183. This is actual representation improvement relative to the weaker hard model.',
    'From identical actual fixed-width burn state, adaptive width raises completed FIT +.0172991060/+.0071308683/+.0129012986 but harms inner -.0146364300/-.0028937388/-.0095028599 versus fixed width. Do not continue this failed adaptive-width recipe or scan tau priors.',
    'Fixed soft Time completed inner versus T2 +.0027558175/-.0083112053/-.0015295098. Only first fold selects1; its frozen outer is -.0120128721 versus actual strongest parent. This local positive did not transfer.',
    'Raw22 soft direct improves inner versus actual V20 hard direct +.6335158809/+.7773554115/+.8405549781. Yet selected blind outer remains -.3295697365/-.3421363733/-.4041588118 versus actual strongest parents. Weak-control improvement is not a new submission gain.',
    'Adaptive Time performs4521/4483/4228 accepted topology moves and5067/5027/4959 accepted width updates. Joint precision off-diagonal ratios are around.30-.38 in final Time sweeps; real correlated leaf computations and functions move, zero inference clipping. No sampler inactivity or numerical failure.',
    'Actual independent soft retained banks use all22 fields. Six normalized split entropies .9165-.9567; four most used fields account for .3268-.4024 of branch visits. This is FIT-trained structural allocation evidence, not causal proof of nuisance fields, variable importance or independent posterior observations.',
    'Posterior mean beats same-bank last draw +.0043437136/+.0303652561/+.0302489514. Predictive-median changes are tiny/mixed; do not repeat decoder tweaks as a new structural branch.',
    'Stage winner delta versus strongest actual local parent is0 via inherited old forest/T2; no new submission ZIP. All three learned/static replay terminal values agree; no demonstrated exploration-policy uplift.',
    'Repeated dev folds, related worlds, finite grammar, finite chains and uncalibrated noise floor remain explicit. Original689 excluded; no official scores or query labels entered FIT/epoch/reward.'
]
review.update(causal_findings=findings, root_interpretation_complete=True, promotion_requires_root_interpretation=False, scientific_promotion=False,
              FIT_split_diagnostic=str(diagnostic), FIT_split_diagnostic_sha256=sha(diagnostic))
write(phase/'FEEDBACK_REVIEW.json', review)
registry = read(ROOT/'PHASES_REVIEWED.json')
entry = dict(phase=str(phase), unique_RESULT_count=50, failed=0, feedback_review_sha256=sha(phase/'FEEDBACK_REVIEW.json'), reviewed_jobs_sha256=sha(phase/'reviewed_jobs.json'))
registry['phases'] = [p for p in registry['phases'] if p['phase'] != str(phase)] + [entry]
total = sum(p['unique_RESULT_count'] for p in registry['phases'])
if total != 899: raise ValueError('Actual unique-job count')
registry.update(total_actual_unique_jobs=total, total_actual_unique_jobs_reviewed=total); write(ROOT/'PHASES_REVIEWED.json', registry)
old = read(ROOT/'SOFT_POSTERIOR_ORIGIN_PROPOSAL.json')
old.update(status='complete_independently_reviewed_not_promoted', completed_counts=dict(inner=27, unique_blind_outer=23, failed=0),
    feedback_review=str(phase/'FEEDBACK_REVIEW.json'), feedback_review_sha256=sha(phase/'FEEDBACK_REVIEW.json'),
    driver_normal_ended=True, scientific_promotion=False, next_action='Change shared cross-tree selection structure; do not scan adaptive-width knobs.')
write(ROOT/'SOFT_POSTERIOR_ORIGIN_PROPOSAL.json', old)
now = datetime.now(timezone(timedelta(hours=8))).isoformat(); proposal_path = ROOT/'SHARED_SPLIT_ORIGIN_PROPOSAL.json'
proposal = dict(status='causal_proposal_not_implemented', implemented=False, engineering_checked=False,
    independently_frozen=False, training_started=False, created=now,
    mechanism='Shared cross-tree posterior over field splitting probabilities',
    actual_source=str(phase/'FEEDBACK_REVIEW.json'), actual_source_sha256=sha(phase/'FEEDBACK_REVIEW.json'),
    actual_FIT_structure_diagnostic=str(diagnostic), actual_FIT_structure_diagnostic_sha256=sha(diagnostic), evidence=findings,
    hypothesis_not_proven='Smooth representation helps independent models substantially against the weaker hard counterpart but their split allocations remain diffuse. Sharing inferred field preferences across all trees may reduce repeated weak partitions and change interaction allocation. The observed counts do not prove which fields are irrelevant or that sparsity will improve prediction.',
    change='Keep successful fixed-width soft representation and its joint leaf posterior. Replace independent uniform feasible-cut choices with a single ensemble-wide field-probability state learned from current FIT topology posterior; the model controls which fields are reused across trees. Do not rescale outputs or scan tree count, widths, depths, seeds or sweep lengths.',
    primary_sources=[dict(title='Linero/Yang SBART', url='https://arxiv.org/abs/1707.09461', inspected=['2.3 eq3 Dirichlet splitting proportions', '2.5 Algorithm1 step7'],
        scope='Borrow shared splitting-prior idea only. FIT-supported topology changes conjugacy, so author simple count Gibbs must not be copied blindly.'),
        dict(title='Linero: Bayesian Regression Trees for High-Dimensional Prediction and Variable Selection',
             url='https://www.tandfonline.com/doi/full/10.1080/01621459.2016.1264957', scope='Primary author abstract motivation; not full implementation audited.')],
    historical_homology=dict(scope='Narrow own four research source directories, not a global novelty guarantee',
        no_code_hit_for=['DART','Dirichlet splitting proportions','Dirichlet split probabilities'],
        actual_source=str(phase/'snapshot/soft_model.py'), actual_source_sha256=sha(phase/'snapshot/soft_model.py'),
        related_existing=['Deterministic NODE entmax field selectors','Soft per-tree bandwidth posterior','Fixed uniform feasible-cut priors'],
        distinction='An inferred shared probabilistic field allocation across a posterior tree ensemble, not deterministic attention gates, learned smoothness or independent uniform routing.'),
    finite_branches=['Actual T2 and forest time/dual strong controls', 'Exact actual V21 fixed-width soft Time control',
        'Time soft with uniform supported-field then supported-cut prior control',
        'Same Time topology prior with shared learned field posterior',
        'Independent raw22 direct dual uniform-field control',
        'Independent raw22 direct dual shared learned field posterior',
        'Same actual learned-field Time bank mean-versus-last decoder control'],
    declared_equations=dict(
        split_probability='For node with supported features F and n_j supported cuts in field j: p(cut j,k | s,node)=s_j/(sum_{l in F}s_l*n_j).',
        prior='s ~ Dirichlet(a/p,...,a/p), with fixed a=p/4 (median scale of author default concentration prior), declared before FIT; no a grid.',
        conditional='Given current ensemble topology, p(s | trees) proportional Dirichlet(s;a/p+current_split_counts) times product_nodes 1/Z_F(s), with Z_F=sum supported field probabilities.',
        proposal='Independent Dirichlet(a/p+current_split_counts) proposal; accept with log ratio sum_nodes(log Z_F(old)-log Z_F(new)). This includes availability normalizers; it is not uncorrected conjugate Gibbs.',
        topology='Grow/prune MH must include weighted split prior and correct forward/reverse proposal probabilities. Uniform-field control differs from old uniform-cut-pair prior, so keep both controls.',
        observations='Counts use only current FIT ensemble topology, not all retained bank draws or query/outer scores.'),
    required_mechanism_controls=['Exact old fixed-width soft source/graph/curves/events/predictions/IDs/step control.',
        'Uniform-field and learned-field branches share actual uniform-field burn state; infer shared probabilities only after burn.',
        'Uniform-field versus old uniform-cut-pair distinguishes cut multiplicity prior change from true shared-probability learning.',
        'Keep bandwidth .1 fixed; do not carry failed adaptive-width updates into the field-allocation treatment.',
        'Mean and last use the same actual learned-field bank, not different seeds or FIT exposures.'],
    necessary_engineering_checks=['Supported-feature/cut probabilities sum1; boundary grow/prune and feature-state reversals are exact.',
        'Tiny enumerated topology detailed balance for unequal field cut counts and unavailable fields; every normalizer belongs to the right current node.',
        'Tiny simplex MH posterior against direct density, including Dirichlet proposal correction; all-supported case reduces to exact count conditional.',
        'Shared split counts reflect current actual tree nodes; repeated retained functions are not treated as new observations.',
        'Actual s movement/entropy/topology/leaf-function changes and shared uniform-field burn identity recorded; no false feature-importance or noise-floor claims.',
        'FIT-only supported cuts/scales/priors, query/selection perturbation isolation, oldIron exact, direct NaN-parent-blind and fresh saved inference exact.'],
    constraints=['Necessary numerical and isolation tests then independent freeze before official-data research.',
        'One finite prior and budget, own-inner complete-state selection before label-blind outer, no reused development fold hidden as independent confirmation.',
        'Original689 sealed; official scores excluded from fit/epoch/policy/calibration; public aggregate only.',
        'Only official training data/local training code, no external weights/data/API, RL, automatic competition upload or interference with other tasks.'],
    external_data_or_weights=False, official_score_used=False, scientific_promotion=False, new_submission_created=False,
    noise_floor_calibrated=False, next_action='Audit corrected shared-field posterior equations, implement a finite paired mechanism, check and independently freeze. Not currently training.')
write(proposal_path, proposal)
c = read(ROOT/'CURRENT_PHASE.json')
c.update(status='complete_independently_reviewed_not_promoted', updated=now, completed_inner=27, completed_outer=23, failures=0,
    actual_counts_at_handoff=dict(inner=27, unique_blind_outer=23, failed=0), total_actual_unique_jobs_reviewed=total,
    driver_normal_ended=True, completed_review=str(phase/'FEEDBACK_REVIEW.json'), next_origin_real_training_started=False,
    next_independent_origin_proposal=str(proposal_path), next_cause_proposal=str(proposal_path), scientific_promotion=False, new_submission_created=False)
write(ROOT/'CURRENT_PHASE.json', c)
prefix = '''最新实测覆盖：soft_origin_v21正常完成27inner+23unique blind、0fail，driver41464正常结束不重启。root独立复核50source/data/model/pred/curve/STAGES哈希、saved推理/双目标metric，并重建所有完整FIT chain bank/events exact。三actualV20 hard/full曲线事件全exact，六历史森林exact，actualT2outer exact；PRE_METRIC_GATE先truth。899actual unique jobs已review含controls/refits，不是899算法。

固定soft对hard completed inner+.034098/+.025518/+.027994；adaptive也改善但同sharedburn对fixed FIT+.017299/+.007131/+.012901、inner-.014636/-.002894/-.009503，拒绝继续adaptive带宽配方。Fixed只dev0 inner+ .002756选1，冻结outer对strong-.012013，没转移。Raw22 independent direct比hard inner+.633516/+.777355/+.840555，但outer仍对strong-.329570/-.342136/-.404159。联合offdiag .30-.38、实际tau/topology/functions更新、floor0，非实现失效。winner对strong0继承，static/learnedterminal同，不推广不出ZIP、不扫tau/treecount/depth/seed/sweeps。

最新SHARED_SPLIT_ORIGIN_PROPOSAL.json仅提案，源码/check/freeze/训练未做。FIT_SPLIT_USAGE_DIAGNOSTIC：六实际独立soft bank全用22field，normalized entropy .9165-.9567/top4 .3268-.4024；不证明无关字段/重要性/因果。下一改树之间共享的field splitting posterior，保留固定tau.1与jointsoft leaf，借鉴SBART Dirichlet原语。必须actualV21 fixedsoft控制、uniform-supported-field control与learned-field同实际burn，raw22 independent dual；不能把uniform cut-pair转uniform field本身当学习。FIT支持限制使s条件含所有node Z_F(s)归一化：Dir(count+a/p)是proposal非直接Gibbs，要MH校正sum(logZold-logZnew)，currenttree counts不能用retained bank重复观测。primary eq3/Algorithm1已读，须tiny simplex/拓扑 detailed balance和normalizer/tests/隔离保存加载后独立freeze。窄历史未找到DART源码，不冒全历史首次。当前无新模型在训，正常结束不是故障，下一半小时落实该合理共享结构，仍22点验收。

'''
text = (ROOT/'SUPERVISOR.txt').read_text(encoding='utf8'); at = text.find('监督本对话 D:\\AI+钢铁')
if at < 0: raise ValueError('Persistent contract')
prompt = prefix+text[at:]; (ROOT/'SUPERVISOR.txt').write_text(prompt, encoding='utf8')
a = read(ROOT/'AUTOMATION_UPDATE.json'); a['prompt'] = prompt; write(ROOT/'AUTOMATION_UPDATE.json', a)
print(dict(actual_reviewed_unique_jobs=total, soft_phase_complete_not_promoted=True, shared_split_implemented=False))

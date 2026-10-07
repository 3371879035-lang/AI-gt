"""Bounded source/primary-method audit. No data arrays, model loads or training."""
from pathlib import Path
import datetime
import hashlib
import json
import re
import urllib.request

BASE = Path(r'D:\AI+钢铁\research')
OUT = BASE / 'overnight_breakthrough_20261003' / 'mechanism_diagnostic'
OUT.mkdir(parents=True, exist_ok=True)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def ref(relative, note, line_numbers=()):
    p = BASE / relative
    lines = p.read_text(encoding='utf-8').splitlines()
    return dict(path=str(p), sha256=sha(p), note=note,
                inspected_lines=[dict(line=i, text=lines[i-1]) for i in line_numbers])

source_records = [
    ref('evening_dream_20261001/local_context_v12/local_context_model.py',
        'Label-free raw metric plus learned query/reference key scores. Exact scalar support innovation sum already present; extra learned context term also present.', (38, 39, 48)),
    ref('bold_search_20261002/learned_retrieval_v29/model.py',
        'Whole lawful FIT-memory learned shared-key top-k exists; target values embedded to 32D and aggregated before learned predictor. This is related, not literal scalar-only decode.', (63, 132, 135, 204)),
    ref('bold_search_20261002/whole_support_v35/model.py',
        'Labels enter conditional ridge solve without neural label-value compression; query-head prediction is a signed scalar-label linear operator. Differentiable representation and deleted-head MAE risk already tested.', (18, 27, 183)),
    ref('bold_search_20261002/rfm_model.py',
        'Kernel label solve and PSD AGOP geometry from fitted-function FIT gradients already exist; not cross-sample target-distance ranking.', (69, 113, 137)),
    ref('bold_search_20261002/crossfit_metric_v2/rfm_model.py',
        'Independent-support teacher held-FIT gradients drive AGOP metric; crossfit RFM already implemented and must not be renamed.', (355, 362, 364, 386)),
    ref('aggressive_origin_20261002/joint_kernel_v5/models.py',
        'FIT low-rank Gaussian function posterior trained by quadratic+logdet marginal likelihood, including learned feature gate. GP evidence is not a new supervision origin here.', (46, 50, 51, 52)),
    ref('bold_search_20261002/t2_residual_v4/model.py',
        'Frozen random tangent/function features with exact declared Gaussian posterior and learned covariance hyperparameters already exist.', (105, 115)),
    ref('evening_dream_20261001/local_context_v12/expert_model.py',
        'Existing relative_rank supervision ranks eight expert errors at each FIT row, then fits gate cross entropy. It does not contrast distances between different samples.', (104, 107, 108, 109)),
]

roots = [BASE/n for n in ('bold_search_20261002', 'evening_dream_20261001',
                          'aggressive_origin_20261002', 'context_dream_20261001',
                          'overnight_breakthrough_20261003')]
patterns = {name: re.compile(pattern, re.I) for name, pattern in {
    'named_rnc': r'\brncloss\b|rank.n.contrast',
    'continuous_contrast': r'continuous.contrast|supervised.contrast',
    'rank_denominator_equation': r'label_diffs.*>=|label_diff.*pos_',
    'pairwise_rank': r'pairwise.*rank|rank.*pairwise',
    'nca_named': r'\bNCA\b|neighbou?rhood.components',
}.items()}
hits = []
searched = 0
for root in roots:
    for p in root.rglob('*.py'):
        # Frozen duplicates and generated publisher copies do not add mechanisms.
        if any(v in p.parts for v in ('snapshot', 'snapshots', 'publication', 'mechanism_diagnostic')):
            continue
        searched += 1
        text = p.read_text(encoding='utf-8', errors='replace')
        found = [name for name, pattern in patterns.items() if pattern.search(text)]
        if found:
            hits.append(dict(path=str(p), sha256=sha(p), matched_patterns=found))

primary_dir = OUT / 'primary_rnc'
primary_dir.mkdir(exist_ok=True)
primary = []
for name in ('loss.py', 'main_rnc.py', 'main_linear.py', 'model.py', 'README.md'):
    url = 'https://raw.githubusercontent.com/kaiwenzha/Rank-N-Contrast/main/' + name
    data = urllib.request.urlopen(url, timeout=20).read()
    p = primary_dir / name
    p.write_bytes(data)
    primary.append(dict(url=url, retrieval_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                        bytes=len(data), sha256=sha(p), path=str(p),
                        used_for='Read-only author-equation/protocol audit; no imported model, weights, dataset or training configuration.'))
paper = primary_dir / '2210.01189.pdf'
primary.append(dict(url='https://arxiv.org/pdf/2210.01189', path=str(paper), sha256=sha(paper),
                    bytes=paper.stat().st_size, inspected='Section3 eq(1)-(3), two-view representation phase and frozen-encoder prediction phase; no proof transferred to proposed adaptation.'))

review_refs = []
for rel in ('bold_search_20261002/retrieval_origin_v29/FEEDBACK_REVIEW.json',
            'bold_search_20261002/whole_support_origin_v35/FEEDBACK_REVIEW.json',
            'evening_dream_20261001/local_context_v12/REPORT.json'):
    p = BASE/rel
    d = json.loads(p.read_text(encoding='utf-8'))
    item = dict(path=str(p), sha256=sha(p), status=d['status'])
    if 'winner_aggregates' in d:
        item['actual_stored_winner_aggregates'] = d['winner_aggregates']
        item['scientific_promotion'] = d.get('scientific_promotion')
    else:
        item['each_fold_positive_vs_stronger_local_history'] = {f:v['positive_vs_stronger_local_history'] for f,v in d['folds'].items()}
        item['outer_evaluations'] = d['outer_evaluations']
    review_refs.append(item)

homology = dict(
    schema='bounded_label_operator_homology_v1',
    captured_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    status='read_only_complete_proposal_only', source_records=source_records,
    scope=dict(roots=list(map(str, roots)), python_sources_searched=searched,
               excluded='Frozen duplicate snapshots, publication copies and this new mechanism_diagnostic directory.',
               project_wide_first_claim=False),
    rnc_search=dict(patterns={k:v.pattern for k,v in patterns.items()}, hits=hits,
                    conclusion='No named RNC, target-distance-ordered contrastive denominator or continuous-contrastive source homologue found in the declared narrow source scope.'),
    primary_sources=primary, historical_completed_evidence=review_refs,
    rejected_as_new=[
        'Plain label-free attention with an explicit support scalar innovation weighted sum: exact primitive already in local_context_v12.',
        'Whole-memory learned-key top-k: already retrieval_origin_v29.',
        'Differentiable ridge/robust conditional label head: already whole_support/robust-origin.',
        'PSD kernel geometry or held-FIT crossfit RFM: already old implementations.',
        'Gaussian joint marginal-likelihood function kernel: already joint_kernel_v5/legacy_kernel/tangent priors.',
    ],
    positive_new_mechanism_claim='Only the FIT target-distance-ordered RNC embedding risk, paired with a fixed literal scalar label decoder, is absent in this bounded inspection. Literal scalar decoding itself is historical.',
    no_model_optimization=True, no_official_fit=True, no_data_packet_loaded=True,
    no_outer_truth_loaded=True, no_training_or_new_candidate=True,
    license_note='Author repository root inspection exposed no LICENSE. Reimplement mathematical equations from paper with attribution; do not distribute copied author implementation absent a resolved license.'
)
(OUT/'SCALAR_LABEL_PATH_HOMOLOGY.json').write_text(json.dumps(homology, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')

proposal = dict(
    schema='rank_geometry_literal_label_proposal_v1', status='proposal_only_not_implemented_or_frozen_or_training',
    homology_path=str(OUT/'SCALAR_LABEL_PATH_HOMOLOGY.json'), homology_sha256=sha(OUT/'SCALAR_LABEL_PATH_HOMOLOGY.json'),
    motivation='Existing trained episodic neural label paths and association risk can ignore sample-specific support labels. The parent-root reports completed association chains with no candidate. Direct scalar-value constraints remove one escape path; cross-sample target-distance geometry changes supervision. Neither diagnosis alone proves cause of score failure.',
    primary=dict(paper='https://arxiv.org/abs/2210.01189', author_repo='https://github.com/kaiwenzha/Rank-N-Contrast',
                 equation='For FIT batch M, d_ij=|r_i-r_j|; s_ij=-||g_theta(x_i)-g_theta(x_j)||_2/2. L_RNC=1/(M(M-1)) sum_i sum_j!=i [logsumexp_{k!=i,d_ik>=d_ij}(s_ik)-s_ij].',
                 ties='Include equal target distances and the positive j in its denominator. Exclude self index. All-equal labels give the uniform-rank tie loss, not an empty denominator.',
                 author_protocol='Two independently augmented image views; RNC encoder phase, then frozen encoder and L1 linear regressor. Original loss uses negative L2 norm, not squared L2, and the encoder does not normalize its output.'),
    proposed_adaptation=dict(
        encoder='Compact label-free row-only Transformer initialized locally from official raw21 continuous plus real spout category; FIT-only normalization. No support labels or parent predictions enter keys.',
        supervision='Use lawful own-FIT row-excluded T2 Time residual r=(trueTime-parentTime)/FITmeanTime as target-distance labels. Parent query teacher trained only on that FIT. No full-deployment weights in fold.',
        views='One distinct-real-ID official FIT batch with no synthetic metallurgical augmentation. Replace original two augmented view count by actual M; explicitly an RNC-inspired single-view adaptation, not full author benchmark or a transferred theorem.',
        phase='Train only encoder on RNC risk; at checkpoint freeze encoder, form complete lawful FIT feature/key/ID and scalar residual memory. No learned scalar output bypass, label-value MLP, affine calibration or adjustable output mix.',
        decoder='For query q, legal same-spout FIT supports excluding actual query ID, w_i=softmax(-||g(q)-g(x_i)||_2/2), delta=sum_i w_i*r_i; Time=legalParentTime+FITmeanTime*delta, Iron=oldparentIron exactly. All FIT inference excludes its own actual ID even if duplicate features exist.',
        median='A deterministic weighted median of the identical scalar residual bank may be a predeclared second decoder; it is not a different trained model. Both decoder checkpoints selected only by own-inner score and must be frozen before any outer truth.',
        scarcity='For a category with no legal support fail closed; unseen query category behavior must be defined before FIT rather than silently using future labels.',
        checkpoint='External truth-only metric process reads saved predictions; neural worker gets FIT labels and query features/IDs only. Preserve current/latest and external best source separately with optimizer/RNG strict resume.'),
    falsification_controls=[
        dict(id='uniform_scalar', what='Uniform weights over the same legal same-spout scalar-memory supports; no encoder optimization. Tests whether any gain is only residual mean correction.'),
        dict(id='initial_frozen_key_scalar', what='Same exact initial encoder/allocation/category support and fixed decoder as the RNC arm; encoder frozen. Tests geometry learning rather than decoder presence.'),
        dict(id='literal_mae_key_scalar', what='Same initial label-free encoder and literal scalar mean decoder trained by correct FIT leave-self-out original-unit MAE. This is a historical-primitive control, not a new algorithm; matched episodes/optimizer updates, disclose computation mismatch.'),
        dict(id='rnc_key_scalar', what='Same initial encoder; RNC target-distance-ordered risk instead of decoder MAE. Compare real samefold frozen key/MAE/RNC checkpoints and actual T2, forest and matched C063.'),
    ],
    finite_cpu_plan=dict(
        scope='One new RNC causal mechanism across three development folds, controls first; no width/seed/temperature/kernel sweep.',
        candidate_batch=128, key_width=32, temperature=2,
        budget='Engineering profile first on synthetic data, then a bounded actual FIT forward/gradient cost gate. Choose a finite frozen checkpoint schedule that fits the remaining root wall-clock deadline; do not claim the ~2h limit has been benchmarked.',
        implement_fast_loss='Sort target distances per anchor and use reverse logcumsumexp over score order; map each tie group to its first eligible denominator. This avoids a dense M^3 tensor and must match author-loop values/gradients on duplicate/zero-distance cases.',
        reference_cost='Pairwise distances O(M^2*d); ranking O(M^2 log M); no dense n^3 GP factorization and no external library/runtime installation needed.',
        stop='Own-inner correct scalar prediction score is the sole effectiveness reward. RNC rank loss decrease, feature-target rank correlation and wrong-label damage are diagnostics. Cold grace and adjacent-checkpoint conditional uncertainty remain scoped to repeated development rows; no noise-floor claim.'),
    required_engineering_gates=[
        'Author loop and sorted tie-safe equation values/autograd agree for distinct, tied, constant targets and identical features; no empty positive denominator.',
        'Keys/search invariant to support label perturbation; weights summing to one and literal scalar affine-equivariance hold exactly or stated numerical tolerance.',
        'Uniform and fixed-key controls share actual support IDs/category rules; learned keys change functions and rank ordering with finite nonzero gradients.',
        'Whole-FIT memory uses actual ID self-exclusion including duplicate features; query IDs absent from teacher FIT/memory.',
        'No query targets in worker/model/optimizer; preprocessing and memory solely FIT; query grouping/permutation invariance and unseen category contract.',
        'Strict source/data/checkpoint hash-bound save/load/resume with optimizer/RNG; selected source references an actual completed latest checkpoint.',
        'Scalar mean/median decode, parent-Time units, oldIron exact and direct NaN-parent blindness if a future independently declared direct arm is added.',
        'Strong actual samefold controls hash/IDs/source checked before new outer metric; no outer or official feedback to reward or epoch choice.',
    ],
    known_risks=[
        'Target-distance representation fitting can memorize noisy residual rankings. It need not improve original-unit MAE/WMAPE.',
        'RNC unnormalized embedding norm can expand and make fixed-temperature weights collapse onto a few supports; record norm, effective support, maximum mass and category-specific coverage.',
        'A conditional median residual is not guaranteed identifiable from available official features; do not assert irreducible noise or that learned geometry repairs it.',
        'Convex scalar averaging cannot extrapolate outside legal support residual range; this is an explicit representation restriction, not an official-label interval inference.',
        'The fixed literal scalar mean primitive is already old. New claim is risk/geometry; median decoding also has historical honest-forest precedent.',
        'The repeated development splits are conditional evidence, not fresh generalization proof or expected official96.53.',
    ],
    rejected_second_line='Do not independently queue another GP marginal or crossfit RFM recipe merely to make two proposals; exact prior implementations are present.',
    next_action='Root and model agent review source/mathematical distinction, then implement necessary gates in a new directory. This document does not authorize or describe a launch.',
    no_training_done=True, no_new_candidate=True
)
(OUT/'RANK_N_CONTRAST_LITERAL_LABEL_PROPOSAL.json').write_text(json.dumps(proposal, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
print(json.dumps(dict(homology_path=str(OUT/'SCALAR_LABEL_PATH_HOMOLOGY.json'),
                      homology_sha256=sha(OUT/'SCALAR_LABEL_PATH_HOMOLOGY.json'),
                      proposal_path=str(OUT/'RANK_N_CONTRAST_LITERAL_LABEL_PROPOSAL.json'),
                      proposal_sha256=sha(OUT/'RANK_N_CONTRAST_LITERAL_LABEL_PROPOSAL.json'),
                      source_count=searched, matched_hits=hits), ensure_ascii=False))

"""Aggregate-only independent actor review; no model load, FIT/query rows or training."""
from pathlib import Path
import datetime
import hashlib
import json
import math
import statistics

BASE = Path(__file__).resolve().parent.parent
PROBE = BASE / 'gpu_concept_probe'

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))

def ref(p):
    return {'path': str(p), 'sha256': sha(p)}

local = read(PROBE / 'LOCAL_SCORE.json')
contract = read(PROBE / 'CONTRACT.json')
assert local['contract_sha256'] == sha(PROBE / 'CONTRACT.json')
assert local['gate_sha256'] == sha(PROBE / 'PRE_METRIC_GATE.json')
assert local['scope'] == 'repeat_f0_inner' and local['LOCAL_ONLY']
assert local['query_truth_kept_local']
for name, expected in contract['source_sha256'].items():
    assert sha(PROBE / 'source' / name) == expected
for name, expected in contract['packet_sha256'].items():
    assert sha(PROBE / 'private_packets' / name) == expected

score_checks = []
for row in local['rows']:
    for role in ('FIT', 'inner'):
        m = row[role]
        calc = 100.0 * (1.0 - 0.5 * m['wmape_iron'] - 0.5 * m['wmape_time'])
        assert abs(calc - m['local_score']) <= 1e-12
        score_checks.append({'arm': row['arm'], 'step': row['step'], 'role': role, 'absolute_score_difference': abs(calc-m['local_score'])})
m = local['fullV16']
assert abs(100.0*(1.0-0.5*m['wmape_iron']-0.5*m['wmape_time'])-m['local_score']) <= 1e-12

records = {}
events_by_arm = {}
artifact_checks = []
for arm in ('P', 'C', 'J'):
    d = PROBE / 'remote_results' / 'runs' / arm
    completed = read(d / 'COMPLETED.json')
    audit = read(d / 'AUDIT_COMPLETED.json')
    gate = read(PROBE / 'remote_results' / 'engineering' / arm / 'GATE.json')
    assert completed['science_updates'] == 500
    assert completed['source_contract_sha256'] == sha(PROBE / 'CONTRACT.json')
    assert not completed['query_truth_present']
    assert gate['pass'] and gate['freshprocess_restore_exact']
    assert audit['pass'] and audit['events_hash_exact']
    assert [x['step'] for x in audit['checks']] == [0, 500]
    assert all(x['saved_gpu_decoder_exact'] and x['all_state_restore_exact'] for x in audit['checks'])
    assert local['all_audits'][arm]['sha256'] == sha(d / 'AUDIT_COMPLETED.json')
    events = [json.loads(x) for x in (d / 'EVENTS.jsonl').read_text(encoding='utf-8').splitlines()]
    assert sha(d / 'EVENTS.jsonl') == completed['events_sha256']
    assert [e['step'] for e in events] == list(range(1, 501))
    for e in events:
        assert e['arm'] == arm
        assert e['counts'] == {'updates': e['step'], 'FIT_row_exposures': 128*e['step'], 'input_derivative_calls': 2*e['step'], 'parameter_backward_calls': e['step']}
        assert all(math.isfinite(e[k]) for k in ('MAE_FIT_units', 'R_match', 'R_zero', 'objective', 'gradient_norm', 'clip_fraction'))
    for point in completed['points']:
        step = point['step']
        for prefix, key in [('step', 'state_sha256'), ('pred', 'prediction_sha256')]:
            p = d / f'{prefix}{step:05d}.pt'
            assert sha(p) == point[key]
            artifact_checks.append(ref(p))
    events_by_arm[arm] = events
    zero = next(x for x in local['rows'] if x['arm'] == arm and x['step'] == 0)
    last = next(x for x in local['rows'] if x['arm'] == arm and x['step'] == 500)
    blocks = []
    for start in range(0, 500, 50):
        block = events[start:start+50]
        blocks.append({'steps': [start+1, start+50], 'batch_MAE_mean': statistics.mean(x['MAE_FIT_units'] for x in block),
                       'R_match_mean': statistics.mean(x['R_match'] for x in block), 'R_zero_mean': statistics.mean(x['R_zero'] for x in block),
                       'gradient_norm_mean': statistics.mean(x['gradient_norm'] for x in block), 'gradient_norm_max': max(x['gradient_norm'] for x in block)})
    records[arm] = {
        'completion_ref': ref(d/'COMPLETED.json'), 'audit_ref': ref(d/'AUDIT_COMPLETED.json'),
        'events_ref': ref(d/'EVENTS.jsonl'), 'engineering_gate_ref': ref(PROBE/'remote_results'/'engineering'/arm/'GATE.json'),
        'initial_model_digest': completed['points'][0]['model_digest'],
        'initial_prediction_sha256': completed['points'][0]['prediction_sha256'],
        'step0': {'FIT': zero['FIT'], 'inner': zero['inner']},
        'step500': {'FIT': last['FIT'], 'inner': last['inner']},
        'inner_score_delta_500_minus_0': last['inner']['local_score']-zero['inner']['local_score'],
        'FIT_score_delta_500_minus_0': last['FIT']['local_score']-zero['FIT']['local_score'],
        'step500_inner_minus_fullV16': last['inner']['local_score']-local['fullV16']['local_score'],
        'step500_FIT_minus_inner_gap': last['FIT']['local_score']-last['inner']['local_score'],
        'inner_target_WMAPE_delta_500_minus_0': {k: last['inner'][k]-zero['inner'][k] for k in ('wmape_iron','wmape_time')},
        'all500_events_read': True, 'batch_curve_50_step_blocks': blocks,
        'encoder_zero_gradient_steps': [x['step'] for x in events if x['gradient_groups']['encoder'] == 0],
        'maximum_output_clip_fraction': max(x['clip_fraction'] for x in events),
        'gradient_clipping_updates': sum(x['gradient_norm'] > 5 for x in events),
        'training_seconds': completed['seconds'],
        'prediction_claim': 'Two saved complete evaluation endpoints only; batch curve is sampled FIT risk, not an inner curve.'
    }
assert len({r['initial_model_digest'] for r in records.values()}) == 1
assert len({r['initial_prediction_sha256'] for r in records.values()}) == 1
assert all([e['batch_indices_sha256'] for e in events_by_arm[a]] == [e['batch_indices_sha256'] for e in events_by_arm['P']] for a in ('C','J'))

inner = {a: records[a]['step500']['inner']['local_score'] for a in records}
decision = {
    'schema': 'independent_actor_real_feedback_decision_v1',
    'written_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'actor': '/root/cloud_evidence_audit',
    'action': 'STOP_CURRENT_RECIPE',
    'LOCAL_SCORE_sha256': sha(PROBE / 'LOCAL_SCORE.json'),
    'action_scope': 'STOP_CURRENT_FROZEN_P_C_J_RECIPE_AFTER_ACTUAL_STEP500',
    'dispatch_instruction': {'continue_arms': [], 'next_endpoint': None, 'cancel_unadmitted_continuations': ['P','C','J'],
                             'do_not_restart_completed_jobs': True, 'stop_overall_research': False,
                             'new_training_admitted_by_this_decision': False},
    'dispatch_consumed': None,
    'dispatch_consumption_note': 'Root must append a separate receipt binding this decision hash to the actual scheduling cancellation. This file does not itself call a scheduler.',
    'selected_actual_point': 0,
    'selected_point_meaning': 'Reference fallback only; all 500 points lose to their shared initial analytic function. Step0 is inherited geometry, not a learned improvement, new candidate, or fullV16.',
    'official_gain_forecast': None,
    'unknown_branch_scores': None,
    'new_candidate_promoted': False,
    'source_and_evidence': {
        'contract': ref(PROBE/'CONTRACT.json'), 'admission': ref(PROBE/'ADMISSION.json'),
        'pre_metric_gate': ref(PROBE/'PRE_METRIC_GATE.json'), 'local_score': ref(PROBE/'LOCAL_SCORE.json'),
        'prior': ref(BASE/'cloud/ACTOR_PRIOR_AND_DECISION_RULES.json'),
        'proposal': ref(BASE/'cloud/PROPOSED_GPU_CONCEPT_STUDY.json'),
        'fullV16_control': ref(BASE/'steel2/SAME_FIT_FULL_V16_RECEIPT.json'),
        'all_saved_artifact_hashes_verified_locally': artifact_checks,
        'current_source_and_packet_manifest_hashes_verified_locally': True,
        'same_initial_model_and_predictions': True,
        'all500_same_batch_indices_across_arms': True,
        'arithmetic_checks': score_checks
    },
    'actual_results': records,
    'actual_matched_comparisons': {
        'fullV16_inner_score': local['fullV16']['local_score'],
        'analytic_step0_inner_score': records['P']['step0']['inner']['local_score'],
        'analytic_step0_minus_fullV16': records['P']['step0']['inner']['local_score']-local['fullV16']['local_score'],
        'C_minus_P_at500': inner['C']-inner['P'], 'J_minus_P_at500': inner['J']-inner['P'], 'C_minus_J_at500': inner['C']-inner['J']
    },
    'decision_reason': [
        'Every active arm improves exact wholeFIT physical error substantially yet worsens both own-inner targets at step500 versus the same initialized analytic function. The effect is not only an Iron/Time tradeoff.',
        'C is worse than its same-step ordinary-risk control P; its small advantage over J does not establish beneficial regularization versus P.',
        'All500 matched batches, nonzero encoder gradients after step1, changing model digests, zero output clipping, finite events and saved-state audits support a valid measured result. No observed inactive or saturation fault explains the result.',
        'The final50 sampledFIT risk still falls. This establishes remaining optimization activity, not evidence that held-inner risk will recover. There is no observed improving inner segment to justify spending the next budget on this exact recipe.',
        'The cross-project history supplies specific precedents for high-capacity contextual/MLP fits reducing training loss without beating the low-order strong baseline. This prior contextual evidence informs resource allocation but is not proof of a universal neural-model limit.',
        'Stop this finite recipe because its demonstrated direction is adverse and no specific evidence-backed benefit question remains for further same-recipe training. Retain artifacts and pursue a different diagnostic question instead of a failed lambda/lr/width/seed grid.'
    ],
    'limits_and_unresolved_questions': [
        'Only step0 and500 have complete inner evaluation. No claim of convergence, plateau, an optimum within0..500, or a necessarily monotone inner decline.',
        'The developmental inner fold has historical reuse. This is local conditional evidence, not fresh confirmation or an official score prediction.',
        'R_match in C remains of order1e-4 while normalizedMAE is of order2e-2. Its isolated parameter-gradient contribution was not logged, so we cannot claim that the intended regularization strength was adequate or that it was inactive.',
        'C constrains a contracted concept derivative, not all coefficient derivatives and not original-input physical smoothness. Its failure does not invalidate all concept models or all Jacobian regularization.',
        'The two analytic source components are not fullV16, and the27-concept compression can discard information. Supervised sameFIT concepts are not row-excluded or end-to-end honest. The current experiment does not isolate compression, label self-influence and contextual coefficient freedom from each other.',
        'All saved GPU decoders/FIT metrics and full state restoration were independently audited. No full500-update trajectory was independently retrained by this actor.',
        'Snapshot score gap does not identify an irreducible noise floor or prove the parent optimal.'
    ],
    'next_question_proposal': {
        'status': 'PROPOSAL_ONLY_NOT_EXECUTED_OR_ADMITTED',
        'question': 'Does the supervised27-concept representation expose enough own-row label influence that the learned coefficient network can exploit a training-only shortcut?',
        'why_materially_different': 'Measure the estimator-to-representation label path of already fitted analytic components and saved models. This is not more training of P/C/J and not stronger regularization by parameter search.',
        'minimum_test': [
            'Use only current1468 FIT features/labels and savedFIT geometry. Hold scaler/knots/penalties/design fixed and derive each native ridge/spline linear smoother including its unpenalized intercept.',
            'Compute per-block sensitivity to own-row log targets and exact conditional leave-one-out coefficients for each row with the same penalty convention; record leverage and any near-singular1-hii denominators. Fail closed where the identity does not apply.',
            'Verify the conditional deletion formula against explicit n-1 solves on a few label-blind predeterminedFIT IDs, with the same frozen design and penalty. Do not silently refit preprocessing or relabel a conditional equation as end-to-end honesty.',
            'Compare native analytic in-sample vs conditional-deleted physicalFIT predictions and concept shifts. Then zero-update decode already saved0/500 P/C/J on original versus conditionally deletedFIT concepts with the same stored neural normalization. This is a diagnostic intervention, not a deployment recipe.',
            'Use no new query/outer/test truth and produce no candidate. Report target-specific magnitude and whether the claimed training advantage depends on the self-influence path; include native0 control to avoid blaming every change on the learned network.'
        ],
        'controlled_contrasts': [
            'Same saved analytic geometry and target transform: own-row included vs conditionally removed from coefficient estimation, with label-freeFIT design held constant.',
            'Same saved neural weights/state: original concept decode vs conditional-deleted concept decode; no optimizer updates.',
            'Step0 native contribution vs step500 learned function under the identical intervention; compare both targets in their original units.'
        ],
        'interpretation': {
            'small_effect': 'Do not blame own-row concept self-influence; focus subsequent hypothesis on variance/context freedom or information lost in compression. No automatic new NN.',
            'large_effect': 'Supports a specific train-representation interface risk, not proof that crossfitting improves score. Any new deployment must keep source/estimator role and support-size aligned and be prospectively compared.',
            'unidentified': 'Do not manufacture a root cause or schedule another large batch simply to accumulate experiments.'
        },
        'homology_limit': 'Conditional head deletion already exists in V35; explicit representation/estimator role separation exists in V36 and overnight crossfit_geometry_transfer. This is a current-representation mechanism diagnostic using those known ideas, not a first algorithm or authorization to rerun a renamed crossfit NN.',
        'source_reuse': [ref(PROBE/'source/source_geometry.py'), ref(PROBE/'source/concept_geometry.py'), ref(PROBE/'source/concept_model.py')],
        'new_algorithm_or_paper_claim': False,
        'estimated_gain': None,
        'train_updates': 0
    },
    'history_refs_read_for_decision': [
        ref(BASE/'steel1/REPORT.md'), ref(BASE/'steel2/REPORT.md'), ref(BASE/'cloud/REPORT.md'),
        ref(BASE/'ROOT_DIAGNOSIS_AND_DIRECTION.txt'), ref(BASE/'OWN_HISTORY_INDEX.json')
    ],
    'actor_actions': {'remote_calls': 0, 'training_updates': 0, 'model_loads': 0,
                      'query_row_labels_read': False, 'frozen_source_modified': False,
                      'aggregate_and_event_review_only': True}
}
out = BASE/'cloud/ACTOR_DECISION_AFTER_500.json'
assert not out.exists(), 'Preserve any existing decision rather than overwrite'
out.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding='utf-8')
print(str(out))
print(sha(out))
print(json.dumps(decision['actual_matched_comparisons'], indent=2))

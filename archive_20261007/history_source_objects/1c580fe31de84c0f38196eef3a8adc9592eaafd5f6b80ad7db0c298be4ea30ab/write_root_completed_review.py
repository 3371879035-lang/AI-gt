"""Aggregate already audited evidence; no model, optimizer or remote calls."""
from pathlib import Path
import json
import hashlib
from datetime import datetime, timezone

BASE = Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def bound(path):
    return {'path': str(path), 'sha256': digest(path)}

def main():
    completed = read(BASE / 'COMPLETED.json')
    audit_path = BASE / 'independent_audit/AUDIT_COMPLETED.json'
    audit = read(audit_path)
    assert completed['active_workers'] == completed['queued'] == 0
    assert completed['actual_updates'] == 180000
    assert audit['passed'] and audit['all_saved_checkpoints_verified']
    assert not audit['complete_training_trajectories_rebuilt']
    assert audit['optimizer_updates_executed'] == 0
    assert len(audit['rows']) == 54
    assert all(all(row[key] for key in (
        'saved_GPU_prediction_exact', 'saved_FIT_evaluation_exact',
        'complete_state_reload_exact', 'inference_left_model_optimizer_sampler_RNG_modes_exact',
        'stationary_decoder_finite', 'query_truth_physically_absent')) for row in audit['rows'])
    diagnostic_path = BASE / 'reviews/completed_diagnostics/153c6dc5ae00bd7faa9ff12f07c23e162dc7d6e9cef18d04fdf910854aa82fe4.json'
    diagnostics = read(diagnostic_path)['completed_trace_summaries']
    assert len(diagnostics) == 27
    assert all(x['complete_actual_trace_scanned'] and x['all_gradients_finite']
               and x['recorded_parameter_hash_changed'] and x['query_truth_absent'] for x in diagnostics)
    decisions = read(BASE / 'POLICY_DECISIONS.json')
    assert len(decisions) == 27
    assert all(not x['unseen_score_invented'] for x in decisions)
    selected = []
    by_chain = {}
    for folder in sorted((BASE / 'reviews/completed_curves').glob('*__to20000')):
        candidates = [(path, read(path)) for path in folder.glob('*.json')]
        path, review = max(candidates, key=lambda pair: pair[1]['created_at_utc'])
        points = review['all_observed_completed_points']
        assert [x['step'] for x in points] == [0, 500, 2000, 6000, 12000, 20000]
        assert not review['evidence_dependencies']['issues']
        assert all(x['own_inner']['independently_recomputed_from_saved_npz'] for x in points)
        best = max(points, key=lambda x: x['own_inner']['local_proxy_score'])
        row = {'scope': review['scope'], 'arm': review['arm'], 'evidence': bound(path),
               'best_completed_step': best['step'],
               'best_own_inner_local_score': best['own_inner']['local_proxy_score'],
               'curves': [{'step': x['step'],
                           'FIT_local_score': x['FIT']['local_proxy_score'],
                           'FIT_wmape_by_target': x['FIT']['wmape_by_target'],
                           'own_inner_local_score': x['own_inner']['local_proxy_score'],
                           'own_inner_wmape_by_target': x['own_inner']['wmape_by_target']}
                          for x in points]}
        selected.append(row)
        by_chain[(review['scope'], review['arm'])] = row
    assert len(selected) == 9 and all(x['best_completed_step'] == 500 for x in selected)
    paired = []
    cold_t2 = [96.39732220299224, 96.43890061252463, 96.47696497532968]
    for fold in range(3):
        scope = f'repeat_f{fold}_inner'
        direct = by_chain[(scope, 'transformer_mae')]
        for arm in ('picnn_gap', 'picnn_implicit_mae'):
            child = by_chain[(scope, arm)]
            paired.append({'fold': fold, 'arm': arm,
                'same_fold_step_inner_delta_vs_direct': [
                    {'step': a['step'],
                     'score_delta': a['own_inner_local_score'] - b['own_inner_local_score'],
                     'wmape_delta_by_target': [v - w for v, w in zip(a['own_inner_wmape_by_target'], b['own_inner_wmape_by_target'])]}
                    for a, b in zip(child['curves'], direct['curves'])],
                'best_completed_delta_vs_cold_T2_foundation': child['best_own_inner_local_score'] - cold_t2[fold]})
    report = {
        'schema': 'root_conditional_energy_batch_review_v1',
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'root_personally_read_complete_curves_and_pairs': False,
        'root_closure_requires_personal_read': True,
        'batch_completed': True, 'normal_driver_must_not_restart': True,
        'completion_authority': bound(BASE / 'COMPLETED.json'),
        'STATE_label_feedback_scheduling_is_stale_and_does_not_override_completion': True,
        'actual_optimizer_updates': 180000, 'completed_segments': 27,
        'independently_saved_decoder_and_FIT_checkpoints': 54,
        'independent_audit': bound(audit_path),
        'independent_audit_identity': bound(BASE / 'independent_audit/AUDIT_DRIVER.json'),
        'source_recipe_freeze': bound(BASE / 'FREEZE.json'),
        'diagnostic_evidence': bound(diagnostic_path),
        'all_actual_scalar_traces_scanned': True,
        'all_training_trajectories_rebuilt': False,
        'nine_complete_curves': selected, 'matched_pairs': paired,
        'policy': {'evidence': bound(BASE / 'POLICY_DECISIONS.json'),
                   'continue_decisions': sum(x['action'] == 'continue' for x in decisions),
                   'administrative_cap_decisions': sum(x['action'] == 'administrative_cap' for x in decisions),
                   'all_real_feedback_used_for_competing_dispatch_order': True,
                   'learned_stop_or_policy_uplift_proven': False,
                   'unknown_branch_scores_invented': False,
                   'independent_training_noise_calibrated': False},
        'interpretation': [
            'All nine own-inner best completed points are step500. Later FIT scores rise strongly while no later inner point exceeds its step500.',
            'This supports observed training/generalization separation under these recipes, not a unique causal explanation, noise floor or failure of every Transformer/energy model.',
            'Finite parameter motion, finite gradients and converged target solvers exclude inactivity or the recorded solver failure as a blanket explanation.',
            'Gap and implicit-MAE paired outcomes versus direct are mixed; different objectives and active capacity prevent a pure loss-only causal claim.',
            'All best new points remain below the actual same-FIT cold T2 foundation. Strong W07/C063 same-FIT control is still not reconstructed.',
            'Repeated development-fold feedback and administrative20k caps do not establish unbiased confirmation, full Dream-RSI/RRSI or learned convergence.'
        ],
        'new_qualified_candidate_or_ZIP': False,
        'official_gain_claimed': False, 'outer_or_test_truth_used': False,
        'next_independent_model_proposal': bound(Path(r'D:\AI+钢铁\research\gpu_next_structure_scout_20261003\MODEL_SELECTED_NEXT_MECHANISM_PROPOSAL.json')),
        'next_research_training_not_yet_launched': True,
    }
    out = BASE / 'reviews/ROOT_CONDITIONAL_ENERGY_BATCH_REVIEW.pending_read.json'
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'report': str(out), 'sha256': digest(out),
                      'curves': selected, 'paired': paired, 'policy': report['policy']}, ensure_ascii=False))

if __name__ == '__main__':
    main()

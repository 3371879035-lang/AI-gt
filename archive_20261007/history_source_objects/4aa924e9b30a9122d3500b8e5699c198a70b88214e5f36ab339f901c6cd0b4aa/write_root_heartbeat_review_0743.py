"""Append a read-only root review of the four newly completed segments."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent
DIAGNOSTIC = BASE / 'reviews/completed_diagnostics/2c38e767bed8685ebf559b8ee6649bcb39bcca3cc102d964b667b240c245424c.json'
EXPECTED = '2c38e767bed8685ebf559b8ee6649bcb39bcca3cc102d964b667b240c245424c'
REVIEW_FILES = {
    'repeat_f1_inner_transformer_mae__to20000': '1d8fe5756cc973d09590aad20f7b107f781789f34b2f5d0ae1262e6abbb252d5',
    'repeat_f2_inner_transformer_mae__to20000': '53eb55964e2e27101b0689587903a3e1866bf9d08b0f9b7dafb5d0c95870d5e5',
    'repeat_f1_inner_picnn_gap__to12000': '7fd5a67048030c4d1b8c45f2d15ad5eec0875cec92c57bb7277d30868e4c381e',
    'repeat_f2_inner_picnn_gap__to12000': 'c518c94a75f05abd9c8e9e8039ab136b6a9382d324030ea18e71a344065a22ff',
}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


assert digest(DIAGNOSTIC) == EXPECTED
diagnostics = json.loads(DIAGNOSTIC.read_text(encoding='utf-8'))
traces = {row['id']: row for row in diagnostics['completed_trace_summaries']}
new = []
for segment, fingerprint in REVIEW_FILES.items():
    path = BASE / 'reviews/completed_curves' / segment / (fingerprint + '.json')
    review = json.loads(path.read_text(encoding='utf-8'))
    assert review['segment'] == segment
    trace = traces[segment]
    assert trace['original_RESULT_sha256'] == review['evidence_dependencies']['segment_receipt_sha256']
    assert trace['all_gradients_finite'] and trace['recorded_parameter_hash_changed']
    assert not review['candidate_selection_or_feedback_reward_modified']
    curve = [
        {
            'step': point['step'],
            'FIT_dual_WMAPE': point['FIT']['wmape_by_target'],
            'own_inner_dual_WMAPE': point['own_inner']['wmape_by_target'],
            'FIT_score': point['FIT']['local_proxy_score'],
            'own_inner_score': point['own_inner']['local_proxy_score'],
        }
        for point in review['all_observed_completed_points']
    ]
    best = max(curve, key=lambda point: point['own_inner_score'])
    last = curve[-1]
    assert best['step'] == 500
    new.append({
        'segment': segment,
        'review_path': str(path),
        'review_sha256': digest(path),
        'complete_observed_checkpoint_curve': curve,
        'best_completed_step_descriptive_only': best['step'],
        'last_minus_best_own_inner_score': last['own_inner_score'] - best['own_inner_score'],
        'matched_same_step_PICNN_vs_direct': review['matched_PICNN_transformer_comparisons'],
        'actual_full_trace_summary': trace,
    })

now = datetime.now(timezone.utc)
record = {
    'schema': 'root_heartbeat_partial_scientific_review_v1',
    'created_at_utc': now.isoformat(),
    'freeze_sha256': digest(BASE / 'FREEZE.json'),
    'completed_trace_snapshot_sha256': EXPECTED,
    'completed_segments_in_trace_snapshot': len(traces),
    'new_segments_personally_read_by_root': new,
    'observations': [
        'The two completed direct 20k chains still select the descriptive best completed point at 500. Their last intervals improved validation, but remained 0.479657 and 0.471497 score below those early points.',
        'Gap versus direct at the matched 12k point is mixed: fold1 +0.03713415154592781 and fold2 -0.078211864960806. These are reused local own-inner comparisons, not a strong-parent or official gain.',
        'All 16 receipt-bound full scalar traces contain finite gradients and changed recorded parameter hashes. The four new traces never exceed gradient clip 10.',
        'The two new gap traces have stationarity below 1e-10 and minimum-target Hessian close to the fixed base curvature 1. This is a scalar diagnostic, not a proof that the learned function is affine or inactive.',
        'Training and validation separation is observed. It does not identify a unique failure cause, calibrated noise floor, full-family training sufficiency, or justify changing a frozen recipe.',
    ],
    'status': 'partial_training_active',
    'independent_saved_decoder_optimizer_RNG_audit_completed': False,
    'full_training_trajectory_rebuilt': False,
    'FIT_metrics_independently_recomputed': False,
    'own_inner_metrics_independently_recomputed_locally': True,
    'new_official_gain_or_qualified_ZIP': False,
    'model_or_policy_or_training_budget_modified': False,
    'other_processes_accessed': False,
    'proposing_model_received_actual_new_feedback': True,
    'next_action': 'Continue healthy frozen chains; independently prepare a new mechanism; launch saved-state audit once only after whole-batch completion.',
}
output = BASE / 'reviews' / ('ROOT_PARTIAL_CURVE_REVIEW_' + now.strftime('%Y%m%dT%H%M%SZ') + '.json')
with output.open('x', encoding='utf-8', newline='\n') as handle:
    json.dump(record, handle, ensure_ascii=False, indent=2)
    handle.write('\n')
print(json.dumps({'path': str(output), 'sha256': digest(output), 'new_segments': len(new), 'curves': [row['complete_observed_checkpoint_curve'] for row in new]}, ensure_ascii=False))

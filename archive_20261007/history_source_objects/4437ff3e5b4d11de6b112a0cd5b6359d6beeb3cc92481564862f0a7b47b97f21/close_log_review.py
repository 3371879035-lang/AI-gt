"""Record the root's completed paired-curve review; no training or selection."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
def read(rel):
    return json.loads((ROOT / rel).read_text(encoding='utf-8'))
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

physical = read('SCORE.json')
log = read('log_coordinate/metrics/SCORE.json')
audit = read('remote_results/log_coordinate/runs/L/AUDIT_COMPLETED.json')
gate = read('log_coordinate/metrics/PRE_METRIC_GATE.json')
completed = read('remote_results/log_coordinate/runs/L/COMPLETED.json')
assert audit['pass'] and gate['pass'] and len(audit['rows']) == 8
assert completed['counts']['updates'] == 500
old = {r['step']: r for r in physical['rows']}
pairs = []
for r in log['rows']:
    m = old[r['step']]
    pairs.append({'step': r['step'], 'physical_FIT': m['FIT'], 'log_FIT': r['FIT'],
                  'physical_inner': m['query'], 'log_inner': r['query'],
                  'log_minus_physical': {role: {k: r[role][k] - m[role][k]
                      for k in r[role]} for role in ('FIT', 'query')}})
events = [json.loads(x) for x in (ROOT/'remote_results/log_coordinate/runs/L/EVENTS.jsonl').read_text(encoding='utf-8').splitlines()]
old_events = [json.loads(x) for x in (ROOT/'remote_results/runs/M/EVENTS.jsonl').read_text(encoding='utf-8').splitlines()]
assert len(events) == len(old_events) == 500
assert all(a['batch_indices_sha256'] == b['batch_indices_sha256'] for a,b in zip(events, old_events))
best_m = max(physical['rows'], key=lambda x: x['query']['local_score'])
best_l = max(log['rows'], key=lambda x: x['query']['local_score'])
now = datetime.now(timezone.utc).isoformat()
report = {
    'status': 'ROOT_PAIRED_FULL_SAVED_CURVES_REVIEW_CLOSED', 'created_utc': now,
    'scope': 'repeat_f0_inner; 1468 FIT, 368 reused development query; LOCAL ONLY',
    'sources': {p: sha(ROOT/p) for p in ['SCORE.json','log_coordinate/metrics/SCORE.json',
        'log_coordinate/metrics/PRE_METRIC_GATE.json','remote_results/log_coordinate/runs/L/AUDIT_COMPLETED.json',
        'actor/NEXT_ACTION.json','log_coordinate/FREEZE.json','architecture_learning/PROPOSAL.json']},
    'actual_log_updates': 500, 'FIT_row_exposures': 64000,
    'all_500_batch_row_hashes_match_ordinary': True,
    'same_initial_saved_predictions_exact_on_observed_FIT_and_query': all(
        physical['rows'][0][k] == log['rows'][0][k] for k in ('fit_eval_sha256','query_prediction_sha256')),
    'paired_full_saved_curves': pairs,
    'descriptive_best_completed_inner': {
        'physical_step': best_m['step'], 'physical_score': best_m['query']['local_score'],
        'log_step': best_l['step'], 'log_score': best_l['query']['local_score'],
        'delta': best_l['query']['local_score']-best_m['query']['local_score'],
        'fullV16_sameFIT_score': log['fullV16']['local_score'],
        'log_minus_fullV16': best_l['query']['local_score']-log['fullV16']['local_score'],
        'selection_or_export_performed': False},
    'first_last_gradient_receipts': [events[0], events[-1]],
    'interpretation': [
        'All seven nonzero completed checkpoints improve local aggregate score versus the actual same-step physical-additive control; step zero predictions match.',
        'The link changes representation and optimization geometry together; this experiment does not isolate one from the other.',
        'At the descriptive inner best step200, both targets improve against the matched physical control, but the strong sameFIT fullV16 remains substantially better.',
        'From log step350 to500, Time FIT and inner both worsen while Iron improves. This interval is not evidence of pure FIT-only overfitting.',
        'Eight independent saved CUDA decoder/FIT/all-state checks passed; this is not full trajectory retraining.',
        'One reused development fold, one seed and a finite first segment do not prove convergence, a class limit, or official-score improvement.',
        'Architecture proposal is a separate bounded topology search. It has not been implemented, admitted, trained or scientifically validated.'
    ],
    'qualified_candidate': False, 'new_zip': None, 'official_gain': None,
    'running_workers_at_last_verified_collection': 0,
    'normal_completed_processes_restart': False
}
out = ROOT/'log_coordinate/ROOT_PAIRED_REVIEW.json'
assert not out.exists(), 'Do not overwrite a completed root review'
write(out, report)
state = {'updated_utc': now, 'latest_completed_method': 'log_coordinate',
    'status': '500_actual_updates_saved_GPU_audited_root_reviewed',
    'authority': str(out), 'authority_sha256': sha(out),
    'active_workers_at_last_verified_collection': 0, 'queued_workers': 0,
    'architecture_search': {'proposal': str(ROOT/'architecture_learning/PROPOSAL.json'),
        'sha256': sha(ROOT/'architecture_learning/PROPOSAL.json'),
        'status': 'PROPOSAL_ONLY_NOT_IMPLEMENTED_NOT_ADMITTED_NOT_RUNNING'},
    'new_qualified_zip': None, 'automatic_next_phase_launch': False}
write(ROOT/'CURRENT_STATE.json', state)
global_path = Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003\CURRENT_STATE.json')
g = json.loads(global_path.read_text(encoding='utf-8'))
old_fields = {k: v for k,v in g.items() if k.startswith('cross_project_')}
write(ROOT/'log_coordinate/PREVIOUS_CROSS_PROJECT_METADATA.json', old_fields)
g.update({'cross_project_latest_authority': str(ROOT/'CURRENT_STATE.json'),
          'cross_project_latest_authority_sha256': sha(ROOT/'CURRENT_STATE.json'),
          'cross_project_gpu_phase_status': state['status'],
          'cross_project_current_worker_count': 0, 'cross_project_current_queued_count': 0,
          'cross_project_next_source_status': state['architecture_search']['status'],
          'cross_project_new_official_gain_or_submission_zip': False,
          'cross_project_actual_completed_new_method_updates': {'physical_main':2000,'log_main':500},
          'cross_project_updated_utc': now})
write(global_path, g)
print(json.dumps({'review': str(out), 'sha256': sha(out),
                  'best': report['descriptive_best_completed_inner'],
                  'NAS': state['architecture_search']['status']}, ensure_ascii=False))

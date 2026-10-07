import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent
RUNTIME = BASE / 'controller_v1/runtime_research_d13b0266d6154b1c8ba590b6c1661970'
SNAPSHOT = RUNTIME / 'snapshots/00000147.json'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(SNAPSHOT) == '350279fb8c79f54c8060b31af3dc0903700b758d796959ec0c91ed9833390424'
envelope = json.loads(SNAPSHOT.read_text(encoding='utf-8'))
state = envelope['state']['controller']['state']
assert state['phase'] == 'await_model_decision'
assert len(state['chains']) == 12
rows = []
for chain_id, chain in state['chains'].items():
    assert chain['head_steps'] == 6000 and chain['status'] == 'at_scored_terminal'
    stage = chain['stage_receipts']['head:6000']
    worker_path = Path(stage['worker_receipt_path'])
    assert sha(worker_path) == stage['worker_receipt_sha256']
    audit_path = Path(stage['saved_audit_path'])
    assert sha(audit_path) == stage['saved_audit_sha256'] and stage['audit_passed']
    worker = json.loads(worker_path.read_text(encoding='utf-8'))
    score = chain['head_scores']['6000']
    assert score['all12_artifacts_audited_before_truth'] and score['own_inner_only']
    assert not score['unknown_branches_scored']
    stat = worker['checkpoint_records'][-1]['statistics']
    stat_path = worker_path.parent / Path(stat['path']).name
    assert sha(stat_path) == stat['sha256']
    fit = json.loads(stat_path.read_text(encoding='utf-8'))
    baseline = state['baseline_metrics'][chain['scope']]
    rows.append({
        'chain_id': chain_id, 'scope': chain['scope'], 'arm': chain['arm'],
        'FIT_joint_score': fit['FIT_only_joint_score'],
        'FIT_WMAPE': fit['FIT_only_WMAPE'],
        'inner_joint_score': score['joint_score'],
        'inner_WMAPE': score['wmape_by_target'],
        'actual_sameFIT_cold_T2_score': baseline['joint_score'],
        'inner_minus_cold_T2': score['joint_score'] - baseline['joint_score'],
        'FIT_minus_inner_score_gap': fit['FIT_only_joint_score'] - score['joint_score'],
        'worker_receipt_sha256': sha(worker_path), 'saved_audit_sha256': sha(audit_path),
        'FIT_statistics_sha256': sha(stat_path),
    })
by_key = {(x['scope'], x['arm']): x for x in rows}
pairs = []
for scope in state['baseline_metrics']:
    marginal = by_key[(scope, 'marginal_ssl_frozen')]
    identity = by_key[(scope, 'identity_ssl_frozen')]
    random = by_key[(scope, 'random_frozen')]
    pairs.append({'scope': scope, 'marginal_minus_identity_score': marginal['inner_joint_score'] - identity['inner_joint_score'], 'marginal_minus_random_score': marginal['inner_joint_score'] - random['inner_joint_score'], 'marginal_minus_cold_T2_score': marginal['inner_minus_cold_T2']})
summary = {}
for arm in ('scratch_mae', 'random_frozen', 'identity_ssl_frozen', 'marginal_ssl_frozen'):
    subset = [row for row in rows if row['arm'] == arm]
    summary[arm] = {key: sum(row[key] for row in subset) / 3 for key in ('FIT_joint_score', 'inner_joint_score', 'inner_minus_cold_T2', 'FIT_minus_inner_score_gap')}
report = {
    'schema': 'root_all12_primary_6000_terminal_scientific_review_v1',
    'at_utc': datetime.now(timezone.utc).isoformat(),
    'source_snapshot': {'path': str(SNAPSHOT), 'sha256': sha(SNAPSHOT)},
    'all12_worker_and_saved_audit_and_FIT_statistics_hashes_pass': True,
    'root_personally_read_all12_terminal_metrics_and_FIT_statistics': True,
    'rows': rows, 'matched_identity_marginal_pairs': pairs, 'arm_means': summary,
    'observations': [
        'No primary head terminal beats actual sameFIT coldT2; this control is not recoveredE235/W07/C063 strongestparent.',
        'Marginal SSL beats random mean but has mixed identity-pair results and is far below coldT2.',
        'Scratch FIT and inner separate; frozen arms must be judged by their own FIT/inner gap, not assumed identical overfit causes.',
        'This is this frozen representation/readout contract only. No theorem or wholeSSL-class failure inferred.',
        '6000 was an administrative primary endpoint. Noise and future branch scores remain uncalibrated/unknown.',
    ],
    'root_agrees_independent_model_primary_gate_stop': True,
    'formal_controller_stop_consumption_pending': True,
    'head12000_or20000_admitted': False,
    'new_scientific_updates': 0, 'new_saved_decoder_audits': 0, 'official_feedback_used': False,
    'full_all60_curve_review': 'Separate independent model review; this root file explicitly reviews all12 primary terminalpoints only.',
}
path = BASE / 'ROOT_PRIMARY_6000_TERMINAL_REVIEW.json'
assert not path.exists()
path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(json.dumps({'path': str(path), 'sha256': sha(path), 'arm_means': summary, 'paired': pairs}, ensure_ascii=False))

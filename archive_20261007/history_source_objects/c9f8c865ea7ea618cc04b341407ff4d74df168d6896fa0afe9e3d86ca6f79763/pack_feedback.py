"""Package only audited FIT A/B aggregates for a human-readable actor decision.

No torch/model imports, packet deserialization, query metrics, training or launch.
Missing completed artifacts produce PENDING, never synthetic observations.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import platform
import statistics

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def bounded(base, relative):
    p = (base / relative).resolve()
    assert p.is_relative_to(base.resolve()), 'Evidence must remain in supplied own mirror'
    return p


def ref(path): return {'path': str(path), 'sha256': sha(path)}


def aggregate_split(split):
    # Defensive redaction even if a future mirror contains a more verbose split.
    out = {k: v for k, v in split.items() if k not in ('ids', 'A_ids', 'B_ids', 'A_indices', 'B_indices')}
    if 'A_ids' in split: out['A_rows'] = len(split['A_ids'])
    if 'B_ids' in split: out['B_rows'] = len(split['B_ids'])
    return out


def mean(rows, key):
    return statistics.fmean(float(v[key]) for v in rows) if rows else None


def summary_block(events, first, last):
    ev = [v for v in events if first <= v['step'] <= last]
    arch = [v['alpha_event'] for v in ev if v['alpha_event']['performed']]
    return {'first_step': first, 'last_step': last, 'actual_W_updates': len(ev),
            'mean_A_minibatch_risk_A_units': mean(ev, 'A_MAE_FIT_units'),
            'mean_B_minibatch_risk_A_units': mean(arch, 'B_MAE_FIT_units'),
            'actual_B_gradient_calls': len(arch), 'actual_alpha_updates': sum(v['applied'] for v in arch),
            'mean_alpha_gradient_norm': mean(arch, 'alpha_gradient_norm'),
            'max_alpha_gradient_norm': max((v['alpha_gradient_norm'] for v in arch), default=None),
            'mean_W_gradient_norm_before_clip': mean(ev, 'W_gradient_norm_before_clip'),
            'max_W_gradient_norm_before_clip': max((v['W_gradient_norm_before_clip'] for v in ev), default=None),
            'clip5_active_events': sum(v['W_gradient_norm_before_clip'] > 5 for v in ev)}


def top_rank_stability(curves):
    out = []
    for previous, current in zip(curves, curves[1:]):
        before = previous['diagnostics']['alpha_top_pairs']
        after = current['diagnostics']['alpha_top_pairs']
        out.append({'from_step': previous['step'], 'to_step': current['step'],
                    'same_target_top_pair_lists': [a == b for a, b in zip(before, after)],
                    'target_top_pair_jaccard': [len(set(a) & set(b)) / len(set(a) | set(b)) for a, b in zip(before, after)],
                    'meaning': 'Alpha-magnitude ranking only; not PT deletion-risk graph stability. All softmax edges remain active.'})
    return out


def arm_feedback(mirror, arm, freeze, freeze_sha):
    run = bounded(mirror, f'runs/{arm}')
    needed = [run / name for name in ('COMPLETED.json', 'AUDIT_COMPLETED.json', 'EVENTS.jsonl')]
    missing = [str(p) for p in needed if not p.is_file()]
    if missing: return {'status': 'PENDING_AUDITED_COMPLETION', 'missing': missing, 'arm': arm}
    report, audit = read(needed[0]), read(needed[1])
    assert report['status'] == 'COMPLETED' and report['kind'] == 'search' and report['arm'] == arm
    assert report['freeze_sha256'] == audit['freeze_sha256'] == freeze_sha and audit['pass'] is True
    assert audit['completed_report_sha256'] == sha(needed[0])
    assert report['query_features_read'] is False and report['query_truth_present'] is False
    assert audit['query_features_read'] is False and audit['query_truth_present'] is False
    assert audit['scientific_retraining_updates'] == 0
    points = freeze['checkpoints']
    assert [p['step'] for p in report['evaluations']] == points
    assert [p['step'] for p in audit['rows']] == points
    assert report['science_updates'] == points[-1]
    assert sha(needed[2]) == report['events_sha256']
    events = [json.loads(v) for v in needed[2].read_text(encoding='utf-8').splitlines()]
    assert [v['step'] for v in events] == list(range(1, points[-1] + 1))
    warmup = freeze['config']['warmup_W_only']
    assert all(v['alpha_event']['performed'] is (v['step'] > warmup) for v in events)
    assert all(v['alpha_and_moments_and_statistics_unchanged_by_W'] is True for v in events)
    for event in events:
        ae = event['alpha_event']
        if ae['performed']:
            assert ae['applied'] is (arm == 'L') and ae['W_and_moments_and_statistics_unchanged'] is True
    curves = []
    artifacts = []
    for point, row in zip(report['evaluations'], audit['rows']):
        assert row['checkpoint_sha256'] == point['checkpoint']['sha256']
        assert all(row[k] is True for k in ('saved_decode_exact', 'all_model_optimizer_RNG_restore_exact', 'all_state_unchanged', 'metrics_exact'))
        for key in ('checkpoint', 'A_prediction', 'B_prediction'):
            path = bounded(mirror, point[key]['path'])
            assert sha(path) == point[key]['sha256'], ('Saved artifact mismatch', str(path))
            artifacts.append({'role': key, 'step': point['step'], 'path': point[key]['path'], 'sha256': point[key]['sha256']})
        curve = {key: point[key] for key in ('name', 'step', 'A', 'B', 'counts', 'diagnostics', 'split', 'checkpoint')}
        curve['split'] = aggregate_split(curve['split'])
        curve['B_minus_A_WMAPE'] = {target: point['B'][target] - point['A'][target] for target in ('wmape_iron', 'wmape_time')}
        curve['B_is_independent_validation'] = False
        curves.append(curve)
    return {'status': 'COMPLETE_INDEPENDENT_SAVED_AUDIT', 'arm': arm,
            'evidence': [ref(p) for p in needed], 'saved_artifacts_verified': artifacts,
            'curves': curves, 'event_blocks': [summary_block(events, a + 1, b) for a, b in zip(points, points[1:])],
            'alpha_rank_stability': top_rank_stability(curves), 'counts': report['counts'],
            'actual_seconds': report['seconds'], 'max_allocated_GPU_bytes': report['max_allocated_GPU_bytes'],
            'audit_scope': audit['scope'], 'PT_extraction_stability': 'NOT_MEASURED_BY_THIS_FEEDBACK_READER',
            'per_edge_gradient_norms': 'NOT_SAVED; only aggregate W and architecture-gradient norms are available'}


def pt_feedback(mirror, arm, freeze_sha):
    path = bounded(mirror, f'research_actor/pt_stability/{arm}/COMPLETED.json')
    if not path.is_file(): return {'status': 'PENDING_ACTUAL_PT_MEASUREMENT', 'arm': arm}
    p = read(path)
    assert p['pass'] is True and p['arm'] == arm and p['freeze_sha256'] == freeze_sha
    assert p['scientific_updates'] == 0 and p['query_features_read'] is False and p['query_truth_present'] is False
    assert p['selected_endpoint'] is None and p['hard_training_admitted'] is False
    assert p['probe_source_sha256'] == sha(HERE / 'pt_stability_probe.py')
    for key in ('admission', 'source_report', 'source_audit'):
        assert sha(bounded(mirror, p[key]['path'])) == p[key]['sha256']
    for row in p['records']:
        assert row['saved_B_decode_exact'] is True and row['all_computational_state_unchanged'] is True
        assert row['new_training_updates'] == 0
        for key in ('checkpoint', 'saved_B_prediction'):
            assert sha(bounded(mirror, row[key]['path'])) == row[key]['sha256']
    return {'status': 'COMPLETE_READ_ONLY_PT_MEASUREMENT', 'evidence': ref(path),
            'records': p['records'], 'adjacent_graph_changes': p['adjacent_graph_changes'], 'limits': p['limits']}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mirror', default=str(ROOT / 'remote_results'))
    args = ap.parse_args()
    mirror = Path(args.mirror).resolve()
    assert mirror.is_relative_to(ROOT.resolve()), 'Only this task mirror is allowed'
    freeze = read(ROOT / 'FREEZE.json')
    assert freeze['kind'] == 'search' and set(freeze['packet_sha256']) == {'FIT.pt'}
    assert freeze['config']['seed'] == 742 and freeze['config']['warmup_W_only'] == 50
    for name, expected in freeze['source_sha256'].items():
        assert Path(name).name == name and sha(ROOT / 'source' / name) == expected
    assert sha(ROOT / 'PROPOSAL.json') == freeze['proposal_sha256']
    assert sha(ROOT / 'DEADLINE_AND_REFLECTION.json') == freeze['policy_sha256']
    freeze_sha = sha(ROOT / 'FREEZE.json')
    arms = {arm: arm_feedback(mirror, arm, freeze, freeze_sha) for arm in ('L', 'U')}
    curve_ready = all(v['status'] == 'COMPLETE_INDEPENDENT_SAVED_AUDIT' for v in arms.values())
    pt = {arm: pt_feedback(mirror, arm, freeze_sha) for arm in ('L', 'U')}
    pt_ready = all(v['status'] == 'COMPLETE_READ_ONLY_PT_MEASUREMENT' for v in pt.values())
    ready = curve_ready and pt_ready
    paired = []
    if curve_ready:
        for left, right in zip(arms['L']['curves'], arms['U']['curves']):
            assert left['step'] == right['step'] and left['split'] == right['split']
            paired.append({'step': left['step'], 'L_minus_U_A': {k: left['A'][k] - right['A'][k] for k in left['A']},
                           'L_minus_U_B': {k: left['B'][k] - right['B'][k] for k in left['B']},
                           'counts_L': left['counts'], 'counts_U': right['counts']})
    package = {'schema': 'FIT_only_architecture_actor_feedback_v1',
               'created_utc': datetime.now(timezone.utc).isoformat(),
               'status': 'READY_FOR_INDEPENDENT_ACTOR_REVIEW' if ready else 'PENDING_ACTUAL_AUDITED_RESULTS',
               'freeze': ref(ROOT / 'FREEZE.json'), 'proposal': ref(ROOT / 'PROPOSAL.json'),
               'deadline_policy': ref(ROOT / 'DEADLINE_AND_REFLECTION.json'),
               'arms': arms, 'same_step_L_vs_U': paired,
               'PT_measurements': pt, 'all_curves_audited': curve_ready, 'all_PT_measurements_complete': pt_ready,
               'decision_made': False, 'next_action': None, 'predicted_gain': None,
               'query_features_loaded': False, 'query_truth_loaded': False,
               'model_or_packet_deserialized': False, 'training_or_gpu_launched': False,
               'artifact_verification_scope': 'Hashed files on the current execution host only',
               'execution_host': {'system': platform.system(), 'node': platform.node()},
               'mirror_is_execution_ROOT': mirror == ROOT.resolve(),
               'complete_local_delivery_verified': False,
               'interpretation_boundaries': [
                   'A trains ordinary weights, B trains/searches architecture; B is not independent validation.',
                   '50 warmup updates have no alpha update; compare alpha learning only after this boundary.',
                   '500 is an administrative first segment. No fixed convergence or learned-stop declaration.',
                   'Uniform alpha top-K stability is tie-order stability, not learned structure evidence.',
                   'Saved alpha rank is not PT deletion ranking. True extraction stability requires authorized FIT-only deletion measurements.',
                   'No per-edge gradients were recorded; do not relabel aggregate W gradients as edge-specific diagnostics.',
                   'Same-phase continuation must retain original config/binding and restore both Adam states/all RNG/samplers; increase only separately admitted cap.',
                   'Frozen nas_worker train starts cold and refuses duplicate driver; use an independent continuation wrapper if continuation is selected.' ]}
    output = HERE / 'LEGAL_FEEDBACK.json'
    output.write_text(json.dumps(package, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({'status': package['status'], 'path': str(output), 'sha256': sha(output),
                      'arms': {k: v['status'] for k, v in arms.items()}}, ensure_ascii=False))


if __name__ == '__main__': main()

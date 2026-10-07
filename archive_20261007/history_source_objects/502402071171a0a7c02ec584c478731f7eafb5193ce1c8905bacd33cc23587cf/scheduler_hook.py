"""Write real completed scalar feedback and emit next live scheduling actions.

This is the minimal integration point for a FUTURE controller. The controller
owns transport and training and must consume every admitted/stop/branch action;
this hook does not start a GPU job or access private metric truth. The local
scorer supplies only already-computed own-inner aggregate feedback.
"""
import copy
import json
from pathlib import Path
from dispatch_adapter import read_json, sha, write_new, next_actions, load_deployment, validate_live_binding
from feedback_contract import validate_completed_receipt, hash_reference, nonnegative_int


def completed_segment(new_freeze_path, current_state_path, completed_aggregate,
                      receipt_path, next_state_path, actions_path):
    freeze = read_json(new_freeze_path)
    current = read_json(current_state_path)
    d, decision_sha = load_deployment()
    validate_live_binding(new_freeze_path, freeze, current, d, decision_sha)
    next_state = copy.deepcopy(current)
    chain = next(s for s in next_state['chains'] if s['name'] == completed_aggregate['chain'])
    assert chain['status'] == 'running'
    start = chain['completed_updates']
    validate_completed_receipt(completed_aggregate, sha(new_freeze_path), freeze['protocol'],
                               expected_chain=chain['name'], expected_scope=chain['scope'], start=start)
    target = completed_aggregate['completed_updates']
    assert target in freeze['protocol']['segment_targets'] and target > start
    points = completed_aggregate['points']
    assert points[-1]['step'] == target
    assert [p['step'] for p in points] == sorted(set(p['step'] for p in points))
    assert all(start < p['step'] <= target or (start == 0 and p['step'] == 0) for p in points)
    assert completed_aggregate['elapsed_seconds'] > 0
    receipt_sha = write_new(receipt_path, completed_aggregate)
    public_points = copy.deepcopy(points)
    for point in public_points:
        point['receipt_sha256'] = receipt_sha
        point['segment_terminal'] = point['step'] == target
    chain['points'].extend(public_points)
    chain.update(completed_updates=target, completed_segments=chain['completed_segments'] + 1,
                 seconds_per_update=completed_aggregate['elapsed_seconds'] / (target - start), status='queued')
    next_state['active_workers'] -= 1
    assert next_state['active_workers'] >= 0
    next_state['elapsed_seconds'] = completed_aggregate['controller_elapsed_seconds']
    next_state['completed_feedback_receipts'].append({'path': str(Path(receipt_path).resolve()), 'sha256': receipt_sha})
    write_new(next_state_path, next_state)
    actions = next_actions(new_freeze_path, next_state_path, actions_path)
    return {'new_state_path': str(Path(next_state_path).resolve()),
            'feedback_receipt_sha256': receipt_sha, 'actions': actions,
            'controller_must_consume_actions_before_next_admission': True,
            'actual_dispatch_performed_by_this_hook': False}


def apply_admission_receipts(actions_path, state_path, continuation_receipts,
                             stop_receipts, branch_receipt, next_state_path):
    """Commit actual consumer acknowledgements, never assume an action ran.

    Caller gives the new controller's real launch identity/job receipt for every
    admitted continuation, stop acknowledgements retaining hash-bound state,
    and a source-edit request receipt if a structural branch was requested.
    """
    actions, state = read_json(actions_path), read_json(state_path)
    d, decision_sha = load_deployment()
    freeze_path = Path(state['source_freeze_path']).resolve()
    freeze = read_json(freeze_path)
    validate_live_binding(freeze_path, freeze, state, d, decision_sha)
    assert actions['schema'] == 'policy_scheduler_actions_v1'
    assert actions['scheduler_input_sha256'] == sha(state_path), 'Stale action: scheduler input state hash differs'
    assert Path(actions['source_freeze_path']).resolve() == freeze_path
    assert actions['source_freeze_sha256'] == state['source_freeze_sha256'] == sha(freeze_path)
    assert actions['policy_decision_sha256'] == decision_sha == freeze['policy_decision_sha256']
    assert actions['policy_code_sha256'] == d['selected_code_sha256'] == freeze['policy_code_sha256']
    assert actions['selected_policy'] == freeze['policy_name'] == d['selected_policy']
    action_sha = sha(actions_path)
    consumed = state.get('consumed_action_sha256s', [])
    assert action_sha not in consumed, 'Action already consumed'
    # One canonical, exclusive claim PER INPUT STATE prevents replay against an
    # older immutable state, even if caller changes output path/action JSON bytes.
    claim_path = freeze_path.parent / 'policy_action_consumption' / (actions['scheduler_input_sha256'] + '.json')
    assert not claim_path.exists(), 'Action input state already consumed'
    assert not Path(next_state_path).exists(), 'Next state already exists'
    expected = {p['chain']: p for p in actions['continue_segments']}
    assert len(expected) == len(actions['continue_segments']), 'Duplicate continuation admission'
    stop_names = {p['chain'] for p in actions['stop_retaining_checkpoint']}
    assert len(stop_names) == len(actions['stop_retaining_checkpoint'])
    assert not set(expected).intersection(stop_names), 'Chain admitted and stopped twice'
    assert set(continuation_receipts) == set(expected), 'Every admitted segment needs an actual launch receipt'
    for name, receipt in continuation_receipts.items():
        proposal = expected[name]
        assert receipt['actually_launched'] is True
        assert receipt['source_freeze_sha256'] == state['source_freeze_sha256']
        assert receipt['target'] == proposal['action']['target']
        hash_reference(receipt['job_sha256'], 'launch job_sha256')
        assert receipt['process_identity']
        chain = next(c for c in state['chains'] if c['name'] == name)
        assert chain['status'] == 'queued', 'Admitted chain is no longer queued'
        assert chain['completed_updates'] == proposal['completed_updates_at_decision'], 'Admitted continuation start differs'
        assert proposal['action']['target'] in freeze['protocol']['segment_targets']
        nonnegative_int(proposal['new_updates_reserved_if_admitted'], 'new reserved updates')
        assert proposal['new_updates_reserved_if_admitted'] == proposal['action']['target'] - chain['completed_updates'] > 0
        chain['status'] = 'running'
        state['reserved_updates'] += proposal['new_updates_reserved_if_admitted']
        state['active_workers'] += 1
    expected_stops = {p['chain']: p for p in actions['stop_retaining_checkpoint']}
    assert set(stop_receipts) == set(expected_stops), 'Every stop requires retained-checkpoint acknowledgement'
    for name, receipt in stop_receipts.items():
        assert receipt['retained'] == expected_stops[name]['action']['retained']
        chain = next(c for c in state['chains'] if c['name'] == name)
        assert chain['status'] == 'queued', 'Stopped chain is no longer queued'
        assert chain['completed_updates'] == expected_stops[name]['completed_updates_at_decision'], 'Stop decision prefix differs'
        chain['status'] = expected_stops[name]['action']['action']
    if actions['structural_branch_request']:
        assert branch_receipt and branch_receipt['source_edit_requested'] is True
        assert branch_receipt['unobserved_score'] is None
        state['structural_branch_request_receipt'] = branch_receipt
    assert state['active_workers'] >= 0
    assert state['active_workers'] <= freeze['max_workers'], 'Worker cap exceeded'
    assert state['reserved_updates'] <= freeze['total_update_budget'], 'Update reservation cap exceeded'
    assert state['reserved_updates'] >= 0
    assert sum(c['status'] == 'running' for c in state['chains']) == state['active_workers']
    state['consumed_action_sha256s'] = consumed + [action_sha]
    write_new(claim_path, {'schema': 'policy_action_input_consumption_claim_v1',
                          'actions_sha256': action_sha, 'input_state_sha256': actions['scheduler_input_sha256'],
                          'source_freeze_sha256': sha(freeze_path), 'policy_decision_sha256': decision_sha,
                          'policy_code_sha256': d['selected_code_sha256'],
                          'next_state_path': str(Path(next_state_path).resolve()),
                          'validated_acknowledgements_commit_pending': True,
                          'simulation_only': freeze.get('integration_fixture_only', False)})
    write_new(next_state_path, state)
    return {'source_freeze_sha256': state['source_freeze_sha256'],
            'actually_launched_segments_acknowledged': len(continuation_receipts),
            'actually_stopped_retaining_incumbent': len(stop_receipts),
            'source_edit_request_acknowledged': bool(branch_receipt),
            'simulation_only': freeze.get('integration_fixture_only', False),
            'new_state_path': str(Path(next_state_path).resolve())}

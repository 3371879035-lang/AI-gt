"""Concrete adapter consumption tests. ALL emitted actions are simulations.

Fixtures copy only real aggregate own-inner historical feedback. A test future
manifest binds those fixtures for API validation, and authorizes no training.
"""
import copy
import json
from pathlib import Path
from dispatch_adapter import HERE, read_json, sha, prepare_future_freeze, next_actions, write_new
from scheduler_hook import completed_segment, apply_admission_receipts


def main():
    decision = read_json(HERE / 'DEPLOYABLE_DECISION.json')
    history = read_json(HERE / 'DISCOVERY_HISTORY.json')['histories']['conditional_energy_v2']
    namespace = 'interface_check_' + sha(HERE / 'DEPLOYABLE_DECISION.json')[:12]
    folder = HERE / namespace
    freeze_path = folder / 'FUTURE_FREEZE_SIMULATION_ONLY.json'
    protocol = next(iter(history['chains'].values()))['protocol']
    manifest = {'schema': 'future_freeze_v1', 'source_freeze_is_new': True,
                'integration_fixture_only': True, 'protocol': protocol,
                'max_workers': 8, 'total_update_budget': 180000,
                'training_authorized_by_this_fixture': False,
                'historical_origin_source_freeze_sha256': history['source_freeze_sha256']}
    freeze_sha = prepare_future_freeze(manifest, freeze_path)
    states = []
    for name, chain in history['chains'].items():
        states.append({'name': name, 'scope': chain['scope'], 'arm': chain['arm'],
                       'protocol': copy.deepcopy(protocol), 'completed_updates': 0,
                       'completed_segments': 0, 'seconds_per_update': 1.0,
                       'status': 'queued', 'points': []})
    initial = {'schema': 'completed_aggregate_scheduler_state_v1', 'source_freeze_sha256': freeze_sha,
               'source_freeze_path': str(freeze_path.resolve()),
               'invalid_executions_as_negative_reward': False, 'reserved_updates': 0,
               'active_workers': 0, 'elapsed_seconds': 0.0, 'chains': states,
               'completed_feedback_receipts': [], 'simulation_only': True}
    initial_path = folder / 'INITIAL_STATE_SIMULATION.json'
    write_new(initial_path, initial)
    admitted = next_actions(freeze_path, initial_path, folder / 'INITIAL_ACTIONS_SIMULATION.json')
    assert len(admitted['continue_segments']) == 8 and len(admitted['deferred']) == 1
    assert admitted['remaining_updates_after_reservation'] == 132000
    assert all(p['action']['retained'] is None for p in admitted['continue_segments'])
    incompatible = copy.deepcopy(manifest)
    incompatible['protocol']['segment_targets'] = [2000, 4000, 8000]
    incompatible['protocol']['minimum_updates'] = 2000
    incompatible['protocol']['checkpoint_steps'] = [0, 500, 2000, 4000, 8000]
    try:
        prepare_future_freeze(incompatible, folder / 'INCOMPATIBLE_MUST_NOT_FREEZE.json')
        raise AssertionError('Incompatible schedule accepted')
    except AssertionError as error:
        assert str(error) != 'Incompatible schedule accepted'
    stopped = copy.deepcopy(initial)
    stopped.update(reserved_updates=54000, elapsed_seconds=1.0)
    receipts = []
    for state in stopped['chains']:
        segment = history['chains'][state['name']]['segments'][0]
        points = copy.deepcopy(segment['reveals'])
        receipt_path = folder / ('aggregate_' + state['name'] + '.json')
        fixture_receipt = {'schema': 'local_own_inner_feedback_receipt_v1',
            'source_freeze_sha256': freeze_sha, 'own_inner_only': True, 'execution_valid': True,
            'chain': state['name'], 'scope': state['scope'], 'points': points,
            'integration_fixture_only': True, 'source_historical_receipt_sha256': segment['receipt_sha256'],
            'worker_receipt_sha256': segment['receipt_sha256'], 'completed_updates': 6000,
            'elapsed_seconds': segment['observed_elapsed_seconds'],
            'controller_elapsed_seconds': segment['observed_elapsed_seconds'],
            'source_historical_freeze_sha256': history['source_freeze_sha256'],
            'no_new_execution_or_model_score_claimed': True}
        receipt_sha = write_new(receipt_path, fixture_receipt)
        for point in points:
            point['receipt_sha256'] = receipt_sha
        state.update(completed_updates=6000, completed_segments=1, points=points,
                     seconds_per_update=segment['observed_elapsed_seconds']/6000)
        receipts.append({'path': str(receipt_path), 'sha256': receipt_sha})
    stopped['completed_feedback_receipts'] = receipts
    stopped_path = folder / 'COMPLETED_STATE_SIMULATION.json'
    write_new(stopped_path, stopped)
    output = next_actions(freeze_path, stopped_path, folder / 'COMPLETED_ACTIONS_SIMULATION.json')
    assert len(output['stop_retaining_checkpoint']) == 9
    assert output['continue_segments'] == []
    assert output['structural_branch_request']['score'] is None
    assert all(p['action']['retained']['step'] == 500 for p in output['stop_retaining_checkpoint'])
    # Consume one receipt through the SAME hook a future live controller calls.
    running = copy.deepcopy(initial)
    running.update(active_workers=8, reserved_updates=48000)
    admitted_names = {p['chain'] for p in admitted['continue_segments']}
    for state in running['chains']:
        if state['name'] in admitted_names:
            state['status'] = 'running'
    running_path = folder / 'RUNNING_STATE_SIMULATION.json'
    write_new(running_path, running)
    name = admitted['continue_segments'][0]['chain']
    original = history['chains'][name]['segments'][0]
    consumed = {'schema': 'local_own_inner_feedback_receipt_v1', 'source_freeze_sha256': freeze_sha,
        'execution_valid': True, 'own_inner_only': True, 'chain': name,
        'scope': history['chains'][name]['scope'], 'points': original['reveals'],
        'completed_updates': 6000, 'elapsed_seconds': original['observed_elapsed_seconds'],
        'controller_elapsed_seconds': original['observed_elapsed_seconds'],
        'integration_fixture_only': True, 'source_historical_receipt_sha256': original['receipt_sha256'],
        'worker_receipt_sha256': original['receipt_sha256'],
        'source_historical_freeze_sha256': history['source_freeze_sha256']}
    hook = completed_segment(freeze_path, running_path, consumed,
        folder / 'HOOK_COMPLETED_RECEIPT_SIMULATION.json', folder / 'HOOK_NEXT_STATE_SIMULATION.json',
        folder / 'HOOK_ACTIONS_SIMULATION.json')
    assert hook['actions']['stop_retaining_checkpoint'][0]['chain'] == name
    assert len(hook['actions']['continue_segments']) == 1
    try:
        apply_admission_receipts(folder / 'HOOK_ACTIONS_SIMULATION.json', folder / 'HOOK_NEXT_STATE_SIMULATION.json',
                                {}, {}, None, folder / 'UNACKNOWLEDGED_MUST_NOT_COMMIT.json')
        raise AssertionError('Unlaunched action acknowledgement accepted')
    except AssertionError as error:
        assert str(error) != 'Unlaunched action acknowledgement accepted'
    scalar_rejections = []
    bad_receipts = []
    extra_receipt = copy.deepcopy(consumed)
    extra_receipt['calibration_labels'] = [1.0, 2.0]
    bad_receipts.append(('extra_receipt_field', extra_receipt))
    extra_point = copy.deepcopy(consumed)
    extra_point['points'][0]['hidden_labels'] = [1.0, 2.0]
    bad_receipts.append(('extra_point_field', extra_point))
    nonscalar = copy.deepcopy(consumed)
    nonscalar['points'][0]['score'] = [1.0, 2.0]
    bad_receipts.append(('nonscalar_score', nonscalar))
    nonfinite = copy.deepcopy(consumed)
    nonfinite['points'][0]['paired_se'] = float('nan')
    bad_receipts.append(('nonfinite_number', nonfinite))
    wrong_checkpoint = copy.deepcopy(consumed)
    wrong_checkpoint['points'][0]['checkpoint_sha256'] = 'unbound'
    bad_receipts.append(('invalid_checkpoint_sha', wrong_checkpoint))
    wrong_scope = copy.deepcopy(consumed)
    wrong_scope['scope'] = 'repeat_f0_outer'
    bad_receipts.append(('wrong_scope', wrong_scope))
    wrong_source = copy.deepcopy(consumed)
    wrong_source['source_freeze_sha256'] = 'f' * 64
    bad_receipts.append(('wrong_source_freeze', wrong_source))
    for label, receipt in bad_receipts:
        try:
            completed_segment(freeze_path, running_path, receipt,
                folder / (label + '_MUST_NOT_RECEIPT.json'), folder / (label + '_MUST_NOT_STATE.json'),
                folder / (label + '_MUST_NOT_ACTIONS.json'))
            raise AssertionError('Bad completed feedback accepted')
        except AssertionError as error:
            assert str(error) != 'Bad completed feedback accepted'
            scalar_rejections.append({'case': label, 'reason': str(error)})
        assert not (folder / (label + '_MUST_NOT_RECEIPT.json')).exists()

    # All acknowledgements below are explicit simulation fixtures. No process
    # launch or remote dispatch occurs in these contract tests.
    initial_actions_path = folder / 'INITIAL_ACTIONS_SIMULATION.json'
    mock_launches = {p['chain']: {'actually_launched': True, 'source_freeze_sha256': freeze_sha,
        'target': p['action']['target'], 'job_sha256': '1' * 64,
        'process_identity': {'kind': 'simulation_only', 'mock_pid': 1}}
        for p in admitted['continue_segments']}
    action_rejections = []
    def reject_action(label, action_data, input_state, launches):
        action_path = folder / (label + '_ACTION_SIMULATION.json')
        write_new(action_path, action_data)
        try:
            apply_admission_receipts(action_path, input_state, launches, {}, None,
                                     folder / (label + '_MUST_NOT_COMMIT.json'))
            raise AssertionError('Bad admission consumption accepted')
        except AssertionError as error:
            assert str(error) != 'Bad admission consumption accepted'
            action_rejections.append({'case': label, 'reason': str(error)})
        assert not (folder / (label + '_MUST_NOT_COMMIT.json')).exists()
    raw_actions = read_json(initial_actions_path)
    bad_policy = copy.deepcopy(raw_actions)
    bad_policy['policy_code_sha256'] = 'f' * 64
    reject_action('wrong_policy_identity', bad_policy, initial_path, mock_launches)
    bad_start = copy.deepcopy(raw_actions)
    bad_start['continue_segments'][0]['completed_updates_at_decision'] = 1
    reject_action('wrong_completed_prefix', bad_start, initial_path, mock_launches)
    occupied = copy.deepcopy(initial)
    occupied['chains'][0]['status'] = 'running'
    occupied['active_workers'] = 1
    occupied_path = folder / 'OCCUPIED_STATE_SIMULATION.json'
    write_new(occupied_path, occupied)
    bad_queue = copy.deepcopy(raw_actions)
    bad_queue['scheduler_input_sha256'] = sha(occupied_path)
    reject_action('chain_not_queued', bad_queue, occupied_path, mock_launches)
    too_many = copy.deepcopy(raw_actions)
    too_many['continue_segments'].extend(copy.deepcopy(too_many['deferred']))
    all_mock = copy.deepcopy(mock_launches)
    for p in too_many['continue_segments']:
        all_mock[p['chain']] = {'actually_launched': True, 'source_freeze_sha256': freeze_sha,
            'target': p['action']['target'], 'job_sha256': '1' * 64,
            'process_identity': {'kind': 'simulation_only', 'mock_pid': 1}}
    reject_action('worker_cap', too_many, initial_path, all_mock)
    heavily_reserved = copy.deepcopy(initial)
    heavily_reserved['reserved_updates'] = 170000
    reserved_path = folder / 'HIGH_RESERVED_STATE_SIMULATION.json'
    write_new(reserved_path, heavily_reserved)
    over_budget = copy.deepcopy(raw_actions)
    over_budget['scheduler_input_sha256'] = sha(reserved_path)
    reject_action('update_budget_cap', over_budget, reserved_path, mock_launches)
    duplicate = copy.deepcopy(raw_actions)
    duplicate['continue_segments'].append(copy.deepcopy(duplicate['continue_segments'][0]))
    reject_action('duplicate_admission', duplicate, initial_path, mock_launches)
    committed_path = folder / 'ADMISSION_COMMITTED_STATE_SIMULATION.json'
    committed = apply_admission_receipts(initial_actions_path, initial_path, mock_launches,
                                       {}, None, committed_path)
    assert committed['simulation_only'] is True
    committed_state = read_json(committed_path)
    assert committed_state['active_workers'] == 8 and committed_state['reserved_updates'] == 48000
    reject_action('stale_action_new_state', raw_actions, committed_path, mock_launches)
    reject_action('replay_same_input_different_output', raw_actions, initial_path, mock_launches)
    invalid = copy.deepcopy(initial)
    invalid['chains'][0]['status'] = 'invalid_execution_preserved'
    invalid_path = folder / 'INVALID_EXECUTION_STATE_SIMULATION.json'
    write_new(invalid_path, invalid)
    invalid_out = next_actions(freeze_path, invalid_path, folder / 'INVALID_EXECUTION_ACTIONS_SIMULATION.json')
    invalid_name = invalid['chains'][0]['name']
    assert all(p['chain'] != invalid_name for p in invalid_out['continue_segments'] + invalid_out['stop_retaining_checkpoint'])
    rejected = []
    for old in decision['blocked_existing_freezes']:
        try:
            next_actions(old['path'], initial_path, folder / 'MUST_NOT_EXIST.json')
            raise AssertionError('Existing freeze accepted')
        except AssertionError as error:
            assert str(error) != 'Existing freeze accepted'
            rejected.append({'path': old['path'], 'reason': str(error), 'sha256_unchanged': sha(old['path']) == old['sha256']})
    mismatched = copy.deepcopy(stopped)
    mismatched['chains'][0]['points'][0]['score'] += 10
    mismatch_path = folder / 'MISMATCHED_FEEDBACK_SIMULATION.json'
    write_new(mismatch_path, mismatched)
    try:
        next_actions(freeze_path, mismatch_path, folder / 'MISMATCH_MUST_NOT_EMIT.json')
        raise AssertionError('Mismatched aggregate accepted')
    except AssertionError as error:
        assert str(error) != 'Mismatched aggregate accepted'
    summary = {'schema': 'policy_adapter_consumption_checks_v1', 'passed': True,
        'decision_sha256': sha(HERE / 'DEPLOYABLE_DECISION.json'),
        'simulation_only': True, 'actual_remote_dispatch': False,
        'implemented': True, 'tested': True, 'adopted_into_live_research_freeze': False,
        'actually_dispatched_to_training': False,
        'initial_admitted': 8, 'initial_deferred': 1, 'retained_500_at_delivered6000': 9,
        'unseen_branch_score': None, 'current_and_historical_freezes_rejected': rejected,
        'invalid_execution_not_a_negative_reward': True, 'aggregate_hash_and_score_mismatch_rejected': True,
        'incompatible_resource_schedule_rejected': True,
        'completed_segment_hook_consumes_hash_bound_feedback': True,
        'missing_actual_launch_acknowledgement_rejected': True,
        'admission_input_state_freeze_and_policy_identities_bound': True,
        'stale_action_and_same_input_replay_rejected': True,
        'queued_prefix_duplicate_reservation_worker_and_budget_checks': True,
        'strict_scalar_receipt_and_point_whitelists': True,
        'admission_rejection_cases': action_rejections,
        'scalar_feedback_rejection_cases': scalar_rejections,
        'fixture_path': str(folder), 'consumer_interface': str(HERE / 'dispatch_adapter.py')}
    write_new(folder / 'INTERFACE_CHECKS.json', summary)
    write_new(HERE / ('INTERFACE_CHECKS_' + sha(HERE / 'DEPLOYABLE_DECISION.json')[:12] + '.json'), summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()

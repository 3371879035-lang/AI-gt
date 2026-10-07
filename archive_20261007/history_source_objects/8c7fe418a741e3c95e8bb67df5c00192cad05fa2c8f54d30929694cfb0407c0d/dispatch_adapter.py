"""A scheduler-consumable adapter; emits actions, never launches training.

Use prepare_future_freeze(future_manifest, output_path) once to bind a NEW freeze
to the selected policy, then next_actions(freeze_path, live_state_path, out).
The live controller consumes continue/stop/branch events. The existing fixed SAM
f0 freeze is unconditionally refused. No policy edits a frozen manifest.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'policies'))
from policy_api import branch_request, validate_visible_state, SUPPORTED_PROTOCOLS
from feedback_contract import validate_completed_receipt, validate_point, nonnegative_int, finite_scalar


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    p = Path(path).resolve()
    assert p.is_relative_to(WORKSPACE), 'Outside authorized workspace'
    assert p.suffix == '.json'
    assert not {'metric_only', 'outer', 'test', '钢铁1', '钢铁2', 'dream-rsi-2'}.intersection(x.lower() for x in p.parts)
    return json.loads(p.read_text(encoding='utf-8-sig'))


def write_new(path, obj):
    p = Path(path).resolve()
    assert p.is_relative_to(WORKSPACE), 'Outside authorized workspace'
    assert not p.exists(), 'Existing freeze or receipt is never overwritten'
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x', encoding='utf-8', newline='\n') as file:
        file.write(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    return sha(p)


def load_deployment():
    decision_path = HERE / 'DEPLOYABLE_DECISION.json'
    d = read_json(decision_path)
    assert d['deployable']
    for name, expected in d['source_hashes'].items():
        assert sha(HERE / name) == expected, 'Policy code no longer matches deployed decision'
    assert sha(d['history_path']) == d['history_sha256']
    assert sha(HERE / 'SELECTION_AND_CRITIC.json') == d['selection_and_critic_sha256']
    assert sha(HERE / 'CHECKS.json') == d['checks_sha256']
    return d, sha(decision_path)


def refuse_existing(path, freeze, decision):
    p = Path(path).resolve()
    digest = sha(p) if p.exists() else None
    for old in decision['blocked_existing_freezes']:
        assert str(p).lower() != str(Path(old['path']).resolve()).lower(), 'Current/historical freeze is immutable'
        assert digest != old['sha256'], 'Current/historical frozen identity cannot be cloned into adoption'
    assert freeze.get('schema') == 'future_freeze_v1', 'Adoption requires a NEW explicitly future freeze'


def validate_protocol(protocol):
    assert protocol in SUPPORTED_PROTOCOLS, 'Resource protocol is outside the replay-supported exact protocols; a new policy/replay decision is required'
    assert protocol['initialization'] in ['cold', 'saved_function']
    steps = protocol['segment_targets']
    assert steps == sorted(set(steps)) and steps[0] > 0
    assert protocol['minimum_updates'] in steps
    checkpoint_steps = protocol['checkpoint_steps']
    assert checkpoint_steps == sorted(set(checkpoint_steps)) and checkpoint_steps[0] == 0
    assert all(s in checkpoint_steps for s in steps)


def prepare_future_freeze(manifest, output_path):
    d, decision_sha = load_deployment()
    frozen = copy.deepcopy(manifest)
    refuse_existing(output_path, frozen, d)
    validate_protocol(frozen['protocol'])
    assert frozen['max_workers'] >= 1 and frozen['total_update_budget'] > 0
    assert frozen['source_freeze_is_new'] is True
    frozen.update(policy_evolution_adopted=True, policy_name=d['selected_policy'],
                  policy_decision_sha256=decision_sha, policy_code_sha256=d['selected_code_sha256'],
                  policy_history_sha256=d['history_sha256'])
    return write_new(output_path, frozen)


def validate_live_binding(freeze_path, freeze, live, decision, decision_sha):
    refuse_existing(freeze_path, freeze, decision)
    validate_protocol(freeze['protocol'])
    assert freeze['policy_evolution_adopted'] is True
    assert freeze['policy_name'] == decision['selected_policy']
    assert freeze['policy_decision_sha256'] == decision_sha
    assert freeze['policy_code_sha256'] == decision['selected_code_sha256']
    assert freeze['policy_history_sha256'] == decision['history_sha256']
    assert live['schema'] == 'completed_aggregate_scheduler_state_v1'
    assert Path(live['source_freeze_path']).resolve() == Path(freeze_path).resolve(), 'State source freeze path differs'
    assert live['source_freeze_sha256'] == sha(freeze_path)
    assert live['invalid_executions_as_negative_reward'] is False
    nonnegative_int(live['reserved_updates'], 'reserved_updates')
    nonnegative_int(live['active_workers'], 'active_workers')
    finite_scalar(live['elapsed_seconds'], 'elapsed_seconds', minimum=0.0)
    assert live['reserved_updates'] <= freeze['total_update_budget']
    assert live['active_workers'] <= freeze['max_workers']
    assert len({s['name'] for s in live['chains']}) == len(live['chains']), 'Duplicate live chain'
    assert sum(s['status'] == 'running' for s in live['chains']) == live['active_workers'], 'Running identity count differs from active workers'
    for state in live['chains']:
        assert state['protocol'] == freeze['protocol']
        validate_visible_state(state)
        for point in state['points']:
            validate_point(point, state['completed_updates'], validate_terminal=False)


def next_actions(freeze_path, state_path, output_path):
    d, decision_sha = load_deployment()
    freeze = read_json(freeze_path)
    live = read_json(state_path)
    validate_live_binding(freeze_path, freeze, live, d, decision_sha)
    feedback = {}
    for reference in live['completed_feedback_receipts']:
        assert sha(reference['path']) == reference['sha256'], 'Completed aggregate receipt hash changed'
        receipt = read_json(reference['path'])
        validate_completed_receipt(receipt, sha(freeze_path), freeze['protocol'])
        feedback[reference['sha256']] = receipt
    module_path = Path(d['selected_code_path'])
    spec = importlib.util.spec_from_file_location('live_selected_policy', module_path)
    policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy)
    remaining = freeze['total_update_budget'] - live['reserved_updates']
    context = {'remaining_update_budget': remaining, 'worker_limit': freeze['max_workers'],
               'completed_time_seconds': live['elapsed_seconds']}
    proposals = []
    stop_actions = []
    valid_states = []
    for chain in live['chains']:
        state = copy.deepcopy(chain)
        assert state['protocol'] == freeze['protocol'], 'Minimum/cap changed after feedback'
        validate_visible_state(state)
        for point in state['points']:
            assert point['receipt_sha256'] in feedback, 'Point has no completed aggregate receipt'
            receipt = feedback[point['receipt_sha256']]
            assert receipt['chain'] == state['name'] and receipt['scope'] == state['scope']
            assert any(p['step'] == point['step'] and abs(p['score'] - point['score']) < 1e-10
                       and abs(p.get('paired_se', 0.02) - point.get('paired_se', 0.02)) < 1e-10
                       and p['checkpoint_reference'] == point['checkpoint_reference']
                       and p['checkpoint_sha256'] == point['checkpoint_sha256']
                       for p in receipt['points']), 'Point differs from bound aggregate feedback'
        valid_states.append(state)
        if state['status'] in ['running', 'invalid_execution_preserved']:
            continue
        if state['status'] != 'queued':
            continue
        before = json.dumps(state, sort_keys=True)
        action = policy.decide(state, copy.deepcopy(context))
        assert json.dumps(state, sort_keys=True) == before
        if action['action'] == 'continue':
            assert action['target'] in freeze['protocol']['segment_targets']
            update_cost = action['target'] - state['completed_updates']
            assert update_cost > 0
            proposals.append({'chain': state['name'], 'scope': state['scope'], 'arm': state['arm'],
                              'completed_updates_at_decision': state['completed_updates'],
                              'action': action, 'new_updates_reserved_if_admitted': update_cost})
        else:
            stop_actions.append({'chain': state['name'], 'completed_updates_at_decision': state['completed_updates'], 'action': action})
    proposals.sort(key=lambda x: (-float(x['action'].get('priority', 0.0)), x['chain']))
    slots = freeze['max_workers'] - live['active_workers']
    admitted = []
    deferred = []
    for proposal in proposals:
        if len(admitted) < slots and proposal['new_updates_reserved_if_admitted'] <= remaining:
            remaining -= proposal['new_updates_reserved_if_admitted']
            admitted.append(proposal)
        else:
            deferred.append(proposal)
    for state in valid_states:
        for stop in stop_actions:
            if stop['chain'] == state['name']:
                state['status'] = stop['action']['action']
    branch = branch_request(valid_states)
    output = {'schema': 'policy_scheduler_actions_v1', 'source_freeze_sha256': sha(freeze_path),
              'source_freeze_path': str(Path(freeze_path).resolve()),
              'scheduler_input_sha256': sha(state_path), 'policy_decision_sha256': decision_sha,
              'policy_code_sha256': d['selected_code_sha256'], 'selected_policy': d['selected_policy'],
              'continue_segments': admitted, 'stop_retaining_checkpoint': stop_actions,
              'deferred': deferred, 'structural_branch_request': branch,
              'unobserved_branch_score': None, 'remaining_updates_after_reservation': remaining,
              'current_SAM_f0_changed': False, 'training_launched': False,
              'integration_fixture_only': freeze.get('integration_fixture_only', False),
              'consumer_requirement': 'Launch only the admitted segments using the NEW freeze; bind completed aggregate receipt hashes before the next call; structural branch needs source edit, critic, NEW freeze, and real feedback'}
    output_sha = write_new(output_path, output)
    return output | {'output_sha256': output_sha}


def main():
    assert str(Path(sys.executable).resolve()).lower() == r'd:\python\python.exe'
    assert sys.flags.dont_write_bytecode and sys.flags.utf8_mode
    p = argparse.ArgumentParser()
    p.add_argument('--freeze', required=True)
    p.add_argument('--state', required=True)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    print(json.dumps(next_actions(args.freeze, args.state, args.out), ensure_ascii=False))


if __name__ == '__main__':
    main()

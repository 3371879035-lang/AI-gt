"""Checks the actual restricted source/observation boundary, not model quality."""
import json
import pathlib
import tempfile
import replay

def main():
    root = pathlib.Path(__file__).resolve().parent
    world = replay.read(root/'world.json')
    reports = []
    # Adversarial source fixtures may write only this model_dream folder.
    for name, source in {
        'file': 'def decide(o):\n return open("secret").read()\n',
        'network': 'import socket\ndef decide(o):\n return {}\n',
        'introspection': 'def decide(o):\n return o.__class__\n',
        'official': 'def decide(o):\n officialscore=1\n return {}\n',
        'targets': 'def decide(o):\n y=o["targets"]\n return {}\n',
    }.items():
        path = root/('contract_fixture_'+name+'.py')
        path.write_text(source, 'utf-8')
        try:
            replay.load_policy(path)
            raise AssertionError('capability accepted: '+name)
        except ValueError as exc:
            reports.append({'capability': name, 'rejected': True, 'reason': str(exc)})
    v0 = replay.read(root/'policy_v0_replay.json')
    v1 = replay.read(root/'policy_v1_replay.json')
    for result in (v0, v1):
        observed = {'root'}
        for row in result['trace']:
            eligible = row['observation']['eligible']
            assert all(node['parent'] in observed for node in eligible)
            assert all('feedback' not in node and 'verdict' not in node and 'parent_delta' not in node for node in eligible)
            assert all(node['id'].startswith('node_') for node in eligible)
            action = replay.invoke(replay.load_policy(root/result['policy']), row['observation'])
            assert action == row['action']
            # Replace every unvisited outcome while retaining exact visited
            # prefix and metadata. The policy cannot observe these replacements.
            tampered = json.loads(json.dumps(world))
            for node in tampered['nodes']:
                if node['id'] not in observed:
                    node['feedback'] = {'valid': True, 'parent_delta': 987654321}
            frontier = [node['meta'] for node in tampered['nodes'] if node['id'] not in observed and node['meta']['parent'] in observed]
            altered = dict(row['observation'], eligible=frontier)
            assert replay.invoke(replay.load_policy(root/result['policy']), altered) == row['action']
            observed.update(row['action'].get('select', []))
    # Genuine unknown leaves never receive fabricated measured values.
    assert sum(node['feedback'] is None for node in world['nodes']) == 1
    zero = {'prefix': world['initial_prefix'], 'eligible': [], 'remaining_attempts': 12}
    assert replay.invoke(replay.load_policy(root/'policy_v1.py'), zero)['stop']
    result = {'status': 'PASS', 'capability_rejections': reports,
              'all_trace_actions_replay_exactly': True, 'unvisited_outcome_mutation_action_invariant': True,
              'public_identifiers_opaque': True, 'parent_must_be_visited': True,
              'unknown_outcome_remains_null': True, 'policy_has_no_input_files_network_officialscore_targets': True,
              'scope': 'Pure policy capability whitelist and restricted observation; not OS-level sandbox or adversarial security proof'}
    replay.dump('CONTRACT_TEST_RESULTS.json', result)
    print(json.dumps(result))

if __name__ == '__main__':
    main()

"""Three pure persistence fixtures; no real runtime, worker, transport, or model."""
import copy
import importlib.util
import json
import sys
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    assert sys.flags.utf8_mode and sys.flags.dont_write_bytecode
    recovery = load('fixture_recovery_v2', HERE / 'recover_download_attention_v2.py')
    native = load('fixture_original_native', HERE / 'warm_runtime_adapter.py')
    expected = {
        'recover_download_attention_v2.py': 'f135e0de9b6e8b86bce5d33ddf133b5ebee3c658fd9dded5ca4daff91453072c',
        'warm_runtime_adapter.py': '31b206933d6b6d08ec04b65b5595e80e29a8dc1248a7b262b3b05b7ed67ebc57',
        'warm_native_transport.py': '3bcfb11c1a61883d36612f9540c47818862e776f134d5aa567e105789c191a29',
    }
    assert {name: recovery.sha(HERE / name) for name in expected} == expected
    unique = uuid.uuid4().hex
    fixture = HERE / ('recovery_persistence_fixture_' + unique)
    original = fixture / 'original_synthetic_runtime'
    original.mkdir(parents=True, exist_ok=False)
    destination = HERE / ('runtime_warm_recovery_fixture_' + unique)
    destination.mkdir(exist_ok=False)
    state = dict(serial=0, history=[], attempted_launches={}, managed={}, attention=None,
                 closed=False, controller_own_identity=None)

    def event(kind, detail=None):
        state['serial'] += 1
        item = dict(serial=state['serial'], event=kind, detail=copy.deepcopy(detail),
                    previous_event_sha256=state['history'][-1]['event_sha256'] if state['history'] else None)
        item['event_sha256'] = native.s.digest(item)
        state['history'].append(item)

    event('runtime_constructed')
    state['controller_own_identity'] = {'synthetic_identity': True}
    event('controller_own_identity_first', state['controller_own_identity'])
    event('intents_committed_before_launch')
    for n in range(8):
        key = 'worker:synthetic_' + str(n)
        attempt = dict(outcome='unknown', kind='worker', synthetic_fixture=True)
        event('launch_attempt_recorded', dict(key=key, attempt=attempt))
        launch = dict(kind='worker', identity={'synthetic_identity': n})
        event('own_child_bound', dict(key=key, launch=launch, chain_id=str(n)))
        state['attempted_launches'][key] = dict(attempt, outcome='identity_bound')
        state['managed'][key] = dict(launch, chain_id=str(n))
    state['controller'] = {'state': {'chains': {str(n): {'status': 'planned' if n < 8 else 'pending'} for n in range(12)}}}
    native.NativeRuntime._verify_history(state)
    assert state['serial'] == 19
    old_state = copy.deepcopy(state)
    old_ref = native.write_once(original / 'snapshots' / '00000019.json', {'state': state})
    attention = dict(reason='synthetic transfer failure', automatic_retry=False, treated_as_negative_model_reward=False)
    state['attention'] = attention
    event('needs_attention', attention)
    native.NativeRuntime._verify_history(state)
    fault_ref = native.write_once(original / 'snapshots' / '00000020.json', {'state': state})
    original_bytes = {p.relative_to(original).as_posix(): p.read_bytes() for p in original.rglob('*') if p.is_file()}

    class FakeController:
        def snapshot(self):
            return copy.deepcopy(old_state['controller'])

    class FixtureConstructor(native.NativeRuntime):
        def __init__(self):
            # Stub only construction; original persistence implementation remains active.
            self.run_dir = original
            self.state = copy.deepcopy(old_state)
            self.controller = FakeController()
            self.persist('runtime_restored_no_relaunch')

    proxy = type('NativeProxy', (), {'NativeRuntime': FixtureConstructor})
    cls = recovery.build_recovery_runtime(proxy, destination, {'fixture_authority': True}, old_ref)
    runtime = cls()
    saved = json.loads((destination / 'snapshots' / '00000020.json').read_text('utf-8'))
    assert runtime.run_dir == destination
    assert runtime.state['managed'] == old_state['managed']
    assert runtime.state['attempted_launches'] == old_state['attempted_launches']
    assert runtime.state['controller'] == old_state['controller']
    native.NativeRuntime._verify_history(saved['state'])
    assert saved['state']['history'][-1]['detail']['completed_worker_relaunches'] == 0
    native.write_once(runtime.run_dir / 'LOCAL_SCORE.json', {'synthetic_output_routing_only': True})
    assert (destination / 'LOCAL_SCORE.json').is_file() and not (original / 'LOCAL_SCORE.json').exists()

    failure_instance = object.__new__(cls)
    failure_instance.run_dir = original
    failure_instance.state = copy.deepcopy(old_state)
    failure_instance.controller = FakeController()
    saved_writer = native.write_once
    def fail_write(*args, **kwargs):
        raise OSError('synthetic persistence failure')
    native.write_once = fail_write
    try:
        try:
            failure_instance.persist('runtime_restored_no_relaunch')
            raise AssertionError('Expected synthetic write failure')
        except OSError:
            assert failure_instance.run_dir == original
    finally:
        native.write_once = saved_writer
    assert original_bytes == {p.relative_to(original).as_posix(): p.read_bytes() for p in original.rglob('*') if p.is_file()}
    assert recovery.sha(fault_ref['path']) == fault_ref['sha256']
    assert 'torch' not in sys.modules
    report = dict(schema='warm_download_recovery_persistence_pure_fixture_v2', status='PASS',
                  source_hashes=expected, fixture_kind='synthetic_file_state_only',
                  checked=['original_base_persist_new_fork_keeps_8_ownership_attempts_and_event_replay',
                           'v2_initialization_routes_LOCAL_SCORE_to_fork_original20_bytes_unchanged',
                           'persist_failure_restores_run_dir_and_retains_original_bytes'],
                  original_constructor_executed=False, actual_recovery_authority_preflight_executed=False,
                  real_runtime_tick_calls=0, SSH_calls=0, process_inspections=0, model_constructions=0,
                  optimizer_updates=0, backward_calls=0, training_launches=0, query_truth_reads=0,
                  synthetic_original_directory=str(original), synthetic_fork_directory=str(destination))
    report_ref = native.write_once(fixture / 'RECEIPT.json', report)
    print(json.dumps(report_ref, ensure_ascii=False))


if __name__ == '__main__':
    main()

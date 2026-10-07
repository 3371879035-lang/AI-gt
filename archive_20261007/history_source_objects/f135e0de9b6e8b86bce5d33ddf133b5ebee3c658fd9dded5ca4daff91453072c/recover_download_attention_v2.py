"""Explicit single transport recovery; original ledgers and training code remain immutable."""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verified(ref):
    assert sha(ref['path']) == ref['sha256'], 'Recovery evidence drift'
    return json.loads(Path(ref['path']).read_text('utf-8-sig'))


def load_pinned_native(authority):
    for name, expected in authority['original_native_source_hashes'].items():
        assert sha(HERE / name) == expected, 'Original native source changed'
    spec = importlib.util.spec_from_file_location('root_warm_original_native', HERE / 'warm_runtime_adapter.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_recovery(authority, native):
    assert authority['schema'] == 'root_warm_download_recovery_admission_v1'
    assert authority['status'] == 'ADMITTED' and authority['scope'] == 'transport_and_ledger_only'
    assert sha(__file__) == authority['recovery_source_sha256']
    config = verified(authority['config'])
    old = verified(authority['last_valid_snapshot'])
    fault = verified(authority['fault_snapshot'])
    for snap in (old, fault):
        assert native.s.digest(snap['state']) == snap['state_sha256']
        native.NativeRuntime._verify_history(snap['state'])
    assert old['state']['serial'] == 19 and fault['state']['serial'] == 20
    assert old['state']['attention'] is None and not old['state']['closed']
    assert len(fault['state']['history']) == len(old['state']['history']) + 1
    assert fault['state']['history'][:-1] == old['state']['history']
    assert fault['state']['history'][-1]['event'] == 'needs_attention'
    assert fault['state']['attention']['reason'] == "Runtime validation failed; no model negative reward: ContractError('Invalid download retained')"
    assert fault['state']['attention']['automatic_retry'] is False
    assert fault['state']['attention']['treated_as_negative_model_reward'] is False
    excluded = {'serial', 'history', 'attention'}
    assert {k:v for k,v in old['state'].items() if k not in excluded} == {k:v for k,v in fault['state'].items() if k not in excluded}
    assert len(old['state']['managed']) == 8
    assert all(v['kind'] == 'worker' for v in old['state']['managed'].values())
    assert all(v['outcome'] == 'identity_bound' for v in old['state']['attempted_launches'].values())
    assert sum(x['status'] == 'pending' for x in old['state']['controller']['state']['chains'].values()) == 4
    diagnosis = verified(authority['transfer_diagnosis'])
    assert diagnosis['transfer_probe']['expected_hash_exact'] and diagnosis['transfer_probe']['returncode'] == 0
    assert len(diagnosis['owned_workers']) == 8
    assert all(x['result_exists'] and x['segment_updates'] == 6000 and x['identity_bound_exact']
               and not x['failed_exists'] and x['identity_status'] == 'confirmed_absent' for x in diagnosis['owned_workers'])
    assert diagnosis['model_constructions'] == diagnosis['optimizer_updates'] == diagnosis['training_launches'] == diagnosis['query_truth_reads'] == 0
    assert sha(authority['repaired_artifact']['path']) == authority['repaired_artifact']['sha256'] == diagnosis['transfer_probe']['remote_reference']['sha256']
    assert authority['additional_model_updates'] == 0 and authority['completed_training_repeats_authorized'] == 0
    assert authority['original_freeze_and_policy_unchanged'] and authority['fault_evidence_retained']
    native.NativeRuntime._previous_driver_inactive(old['state']['controller_own_identity'])
    return config, old


def build_recovery_runtime(native, destination, authority_ref, original_snapshot_ref):
    destination = Path(destination).resolve()
    assert destination.parent == HERE and destination.name.startswith('runtime_warm_recovery_')

    class RecoveryRuntime(native.NativeRuntime):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # Original admission/config remains the canonical anchor; all new
            # ledger and LOCAL_SCORE outputs use the explicitly admitted fork.
            self.run_dir = destination

        def persist(self, event, detail=None):
            if event == 'runtime_restored_no_relaunch':
                detail = {'explicit_recovery_authority': authority_ref, 'original_snapshot': original_snapshot_ref,
                          'original_attention_evidence_retained': True, 'completed_worker_relaunches': 0}
            original_directory = self.run_dir
            self.run_dir = destination
            try:
                return super().persist(event, detail)
            finally:
                self.run_dir = original_directory

    return RecoveryRuntime


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--authority', required=True)
    parser.add_argument('--authority-sha256', required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    assert args.execute and sys.flags.utf8_mode and sys.flags.dont_write_bytecode
    authority_ref = dict(path=args.authority, sha256=args.authority_sha256)
    authority = verified(authority_ref)
    native = load_pinned_native(authority)
    config, old = validate_recovery(authority, native)
    destination = Path(authority['new_ledger_directory']).resolve()
    assert not destination.exists(), 'Never launch a second recovery runtime'
    destination.mkdir(exist_ok=False)
    cls = build_recovery_runtime(native, destination, authority_ref, authority['last_valid_snapshot'])
    runtime = cls(config, authority['config']['sha256'], snapshot=old)
    import psutil
    process = psutil.Process(os.getpid())
    argv = process.cmdline()
    runtime.state['controller_own_identity'] = dict(pid=process.pid, create_time=process.create_time(),
        executable=process.exe(), argv=argv, argv_sha256=native.s.digest(argv))
    runtime.persist('controller_own_identity_first', runtime.state['controller_own_identity'])
    while not runtime.state['closed'] and runtime.state['attention'] is None:
        runtime.tick()
        if not runtime.state['closed'] and runtime.state['attention'] is None:
            time.sleep(10)


if __name__ == '__main__':
    main()

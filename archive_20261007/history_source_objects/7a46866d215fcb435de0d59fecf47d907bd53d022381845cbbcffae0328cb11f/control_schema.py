"""Source-only SCARF stage messages; no process, transport or data loading.

Synthetic receipts use the same schema but can never enter live mode.
All update counts are optimizer/backward calls, not construction or epochs.
"""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path

SCOPES = tuple('repeat_f%d_inner' % i for i in range(3))
ARMS = ('scratch_mae', 'random_frozen', 'identity_ssl_frozen', 'marginal_ssl_frozen')
SSL_ARMS = ARMS[2:]
SSL_TARGET = 6000
HEAD_TARGETS = (6000, 12000, 20000)
STUDY_KEYS = {'freeze_sha256', 'proposal_sha256', 'source_bundle_sha256',
              'environment_sha256', 'raw_coordinate_amendment_sha256'}
FIT_KEYS = {'FIT_features_sha256', 'ordered_FIT_ids_sha256'}
HEAD_KEYS = FIT_KEYS | {'FIT_targets_sha256', 'query_features_sha256', 'ordered_query_ids_sha256'}
AUDIT_FLAGS = ('source_and_freeze_exact', 'ordered_IDs_exact', 'all_artifact_hashes_exact',
               'freshprocess_disk_saved_decode_checked', 'complete_optimizer_RNG_stats_checked',
               'query_truth_physically_absent', 'frozen_SSL_boundary_exact')


class ContractError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise ContractError(message)


def canonical_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                      allow_nan=False).encode('utf-8')


def digest(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def hash64(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def counter(value):
    return type(value) is int and value >= 0


def chain_id(scope, arm):
    require(scope in SCOPES and arm in ARMS, 'Unknown scope/arm is not an admitted branch')
    return scope + '__' + arm


def ids_sha(ids):
    return hashlib.sha256('\n'.join(map(str, ids)).encode('utf-8')).hexdigest()


def stage_binding(scope_binding, stage):
    keys = FIT_KEYS if stage == 'ssl' else HEAD_KEYS
    require(stage in ('ssl', 'head'), 'Unknown stage')
    require(set(scope_binding) == HEAD_KEYS, 'Exact scope feature/target/ID binding required')
    require(all(hash64(v) for v in scope_binding.values()), 'Scope hashes must be SHA256')
    return {k: scope_binding[k] for k in sorted(keys)}


def validate_study(contract):
    require(contract.get('schema') == 'feature_stage_study_contract_v1', 'Study contract schema')
    require(type(contract.get('simulation_only')) is bool, 'Explicit simulation mode required')
    require(set(contract.get('study_binding', {})) == STUDY_KEYS, 'Exact study binding required')
    require(all(hash64(v) for v in contract['study_binding'].values()), 'Exact study hash identities')
    require(set(contract.get('scopes', {})) == set(SCOPES), 'Exactly three own-inner scopes')
    require(set(contract.get('seeds', {})) == set(SCOPES), 'Same frozen seed per paired fold')
    require(all(type(v) is int for v in contract['seeds'].values()), 'Fixed integer seeds')
    for b in contract['scopes'].values():
        stage_binding(b, 'head')
    require(counter(contract.get('max_workers')) and 1 <= contract['max_workers'] <= 8, 'Worker cap <=8')
    require(contract.get('threads_per_worker') == 2, 'Exactly two threads per worker')
    require(contract.get('SSL_target') == SSL_TARGET, 'Fixed feature-only SSL6000')
    require(contract.get('head_targets') == list(HEAD_TARGETS), 'Fixed common head6000/12000/20000')
    require(hash64(contract.get('policy_source_sha256')), 'Freeze must bind the independent model policy source')
    require(hash64(contract.get('local_scorer_source_sha256')), 'Freeze must bind the local scorer source')
    require(isinstance(contract.get('runtime_output_root'), str), 'Private stage output root required')
    env = contract.get('environment_contract', {})
    require(set(env) == {'path', 'sha256'} and isinstance(env['path'], str) and hash64(env['sha256']),
            'Pinned production environment contract required')
    require(set(contract.get('stage_capsules', {})) == set(SCOPES), 'Exactly admitted raw stage capsules')
    for record in contract['stage_capsules'].values():
        require(set(record) == {'ssl', 'head'}, 'Separate feature-only SSL and FIT-labeled head capsules')
        for capsule in record.values():
            require(set(capsule) == {'path', 'manifest_sha256'} and isinstance(capsule['path'], str)
                    and hash64(capsule['manifest_sha256']), 'Stage capsule binding')
    require(set(contract.get('T2_reference_bindings', {})) == set(SCOPES), 'Frozen actual T2 reference identities')
    for scope, ref in contract['T2_reference_bindings'].items():
        require(set(ref) == {'prediction_sha256', 'source_result_sha256', 'saved_audit_sha256',
                            'ordered_FIT_ids_sha256', 'ordered_query_ids_sha256'}, 'T2 reference binding schema')
        require(all(hash64(v) for v in ref.values()), 'T2 reference hashes')
        require(ref['ordered_FIT_ids_sha256'] == contract['scopes'][scope]['ordered_FIT_ids_sha256']
                and ref['ordered_query_ids_sha256'] == contract['scopes'][scope]['ordered_query_ids_sha256'],
                'Actual T2 must match current own-FIT and query IDs')
    # No live authority is inferred from a runnable controller or an engine ceiling.
    if not contract['simulation_only']:
        admission = contract.get('root_live_admission')
        require(isinstance(admission, dict), 'Production requires explicit root admission receipt')
        require(set(admission) == {'path', 'sha256'}, 'Root admission reference schema')
        require(hash64(admission['sha256']) and file_sha(admission['path']) == admission['sha256'], 'Root admission bytes')
        receipt = json.loads(Path(admission['path']).read_text(encoding='utf-8-sig'))
        require(receipt.get('schema') == 'feature_stage_root_live_admission_v1'
                and receipt.get('live_launch_authorized') is True
                and receipt.get('simulation_only') is False
                and receipt.get('study_binding') == contract['study_binding'], 'Root admission exact scope')
        require(all(receipt.get(k) is True for k in ('actual_FIT_engineering_passed', 'CUDA_engineering_passed',
                    'freshprocess_saved_audit_passed', 'source_packet_environment_freeze_passed')),
                'Production admission engineering gates incomplete')
    return contract


def validate_worker_receipt(intent, result):
    require(result.get('schema') == 'feature_stage_worker_receipt_v1', 'Worker receipt schema')
    require(result.get('status') == 'completed', 'Only completed segments are execution evidence')
    require(result.get('intent_sha256') == digest(intent), 'Receipt does not bind actual launch intent')
    for k in ('simulation_only', 'chain_id', 'scope', 'arm', 'stage', 'seed', 'study_binding', 'scope_binding'):
        require(result.get(k) == intent[k], 'Worker identity mismatch: ' + k)
    require(result.get('start_step') == intent['start_step']
            and result.get('stage_completed_steps') == intent['target_step'], 'Exact stage target required')
    updates = intent['target_step'] - intent['start_step']
    require(counter(result.get('start_step')) and counter(result.get('stage_completed_steps')), 'Integer stage clocks')
    require(updates > 0 and all(counter(result.get(k)) and result.get(k) == updates for k in
                ('segment_updates', 'backward_calls', 'optimizer_steps')), 'Real update/backward counts differ')
    require(result.get('parent_checkpoint_sha256') == intent['parent_checkpoint_sha256'], 'Resume parent is not actual terminal')
    require(result.get('ssl_boundary_checkpoint_sha256') == intent['ssl_boundary_checkpoint_sha256'], 'SSL boundary changed')
    require(result.get('query_truth_physically_absent') is True
            and result.get('query_metrics_computed') is False, 'Worker may not receive or score query truth')
    require(finite(result.get('elapsed_seconds')) and result['elapsed_seconds'] >= 0, 'Actual elapsed cost required')
    terminal = result.get('terminal_checkpoint', {})
    require(set(terminal) == {'path', 'sha256', 'complete_state_sha256'}, 'Complete terminal state reference')
    require(isinstance(terminal['path'], str) and hash64(terminal['sha256'])
            and hash64(terminal['complete_state_sha256']), 'Terminal state hash identities')
    if intent['stage'] == 'ssl':
        require(intent['arm'] in SSL_ARMS and intent['target_step'] == SSL_TARGET, 'Only fixed SSL endpoints')
        require(result.get('FIT_targets_physically_absent') is True
                and result.get('query_features_physically_absent') is True, 'SSL feature-only packet closure')
        require(result.get('prediction') is None and result.get('score') is None, 'SSL has no prediction/reward')
    else:
        p = result.get('prediction', {})
        require(set(p) == {'path', 'sha256', 'ordered_query_ids_sha256'}, 'Terminal prediction reference')
        require(isinstance(p['path'], str) and hash64(p['sha256'])
                and p['ordered_query_ids_sha256'] == intent['scope_binding']['ordered_query_ids_sha256'], 'Prediction IDs changed')
        require(result.get('score') is None, 'No worker-provided quality')
    return updates


def validate_saved_audit(intent, result, result_sha, audit):
    require(audit.get('schema') == 'feature_stage_saved_audit_v1', 'Saved audit schema')
    require(audit.get('simulation_only') == intent['simulation_only'], 'Fixture audit cannot become live evidence')
    require(audit.get('worker_receipt_sha256') == result_sha and hash64(result_sha), 'Audit receipt hash')
    require(audit.get('intent_sha256') == digest(intent), 'Audit intent binding')
    require(audit.get('study_binding') == intent['study_binding'] and audit.get('scope_binding') == intent['scope_binding'],
            'Audit source/packet/ID binding')
    require(audit.get('stage') == intent['stage'] and audit.get('stage_completed_steps') == intent['target_step'], 'Audit exact stage')
    require(audit.get('terminal_checkpoint_sha256') == result['terminal_checkpoint']['sha256']
            and audit.get('complete_state_sha256') == result['terminal_checkpoint']['complete_state_sha256'], 'Audit complete terminal state')
    require(audit.get('passed') is True and audit.get('optimizer_updates') == 0, 'Saved audit is not zero-update passed')
    require(all(audit.get(k) is True for k in AUDIT_FLAGS), 'Required saved/source/ID/decode audit proof absent')
    if intent['stage'] == 'head':
        require(audit.get('prediction_sha256') == result['prediction']['sha256'], 'Audit prediction bytes')
    return audit

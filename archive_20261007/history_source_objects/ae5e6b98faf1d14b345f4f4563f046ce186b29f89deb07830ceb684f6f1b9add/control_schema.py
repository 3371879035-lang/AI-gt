"""Closed, source-only protocol for the fixed 12-chain warm adaptation batch.

This module never launches a process, imports a model, or loads query truth.
Synthetic receipts remain explicitly synthetic. A production contract needs a
new freeze and admissions; the ancestor freeze supplies provenance only.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

SCOPES = tuple('repeat_f%d_inner' % i for i in range(3))
ARMS = ('marginal_tether', 'marginal_plain', 'identity_tether', 'identity_plain')
PARENT_ARMS = ('marginal_ssl_frozen', 'identity_ssl_frozen')
STAGE = 'supervised_adaptation'
TARGET = 6000
POINTS = [0, 500, 2000, 6000]
WORKER_SOURCES = {'feature_model.py','adaptation_engine.py','packet_contract.py',
                  'research_worker.py','saved_audit.py','control_schema.py'}
PROPOSAL_SHA = '3927c8b94ad26a80c06514f209b9a5c107e7e4755a1ecb19ade636edc71e5699'
OLD_CLOSURE_SHA = '59ac6481648c86c1bc231e7ac2125d3b532bfc2b891fcf5be15f53073cdb3ca2'
OLD_FREEZE_SHA = '676684084b421be144cbab91e3daa8e637bf794f26e86ca850dcc8e360c17eab'
STUDY_KEYS = {'proposal_sha256', 'model_bundle_sha256', 'source_bundle_sha256',
              'environment_sha256', 'freeze_sha256', 'old_root_closure_sha256',
              'old_source_freeze_sha256', 'raw_coordinate_amendment_sha256'}
SCOPE_KEYS = {'FIT_features_sha256', 'FIT_targets_sha256', 'ordered_FIT_ids_sha256',
              'query_features_sha256', 'ordered_query_ids_sha256'}
INITIAL_KEYS = {'initial_model_sha256', 'head_moments_sha256', 'row_rng_sha256',
                'reference_cache_sha256', 'v0_sha256', 'transformed_optimizer_sha256'}
PARENT_KEYS = {'result', 'saved_audit', 'checkpoint', 'complete_state_sha256',
               'original_study_binding', 'original_scope_binding', 'source_hashes',
               'parent_arm', 'seed', 'inherited_SSL_steps', 'inherited_head_steps'}
COMMON_KEYS = {'simulation_only', 'chain_id', 'scope', 'arm', 'stage', 'seed',
               'study_binding', 'scope_binding', 'parent_binding', 'initial_state_binding'}
INTENT_KEYS = COMMON_KEYS | {'schema', 'start_step', 'target_step', 'checkpoint_points',
                             'stage_capsule', 'audit_capsule', 'environment_contract',
                             'threads', 'output_dir', 'root_live_admission', 'engine_admission'}
RESULT_KEYS = COMMON_KEYS | {'schema', 'status', 'intent_sha256', 'start_step',
    'stage_completed_steps', 'segment_updates', 'backward_calls', 'optimizer_steps',
    'inherited_SSL_steps', 'inherited_head_steps', 'ancestry_completed_steps',
    'elapsed_seconds', 'identity', 'source_hashes', 'checkpoint_records',
    'query_truth_physically_absent', 'query_features_physically_absent',
    'query_metrics_computed', 'prediction', 'score', 'scalar_trace', 'terminal_checkpoint',
    'engineering_only', 'automatic_retry'}
AUDIT_FLAGS = ('source_and_freeze_exact', 'ordered_IDs_exact', 'all_artifact_hashes_exact',
    'freshprocess_disk_saved_decode_checked', 'complete_optimizer_all_RNG_checked',
    'reference_cache_and_head_moments_checked', 'query_truth_physically_absent',
    'all_saved_points_checked', 'evaluation_state_unchanged')
AUDIT_KEYS = COMMON_KEYS | {'schema', 'passed', 'intent_sha256', 'worker_receipt_sha256',
    'stage_completed_steps', 'optimizer_updates', 'backward_calls', 'identity',
    'saved_points'} | set(AUDIT_FLAGS)
CONTRACT_KEYS = {'schema', 'simulation_only', 'study_binding', 'scopes', 'seeds',
    'source_files', 'controller_source_files', 'parents', 'initial_states', 'stage_capsules', 'audit_capsules',
    'environment_contract', 'proposal', 'old_root_closure', 'future_freeze',
    'parent_transition_admission', 'root_live_admission', 'max_workers',
    'threads_per_worker', 'runtime_output_root', 'T2_reference_bindings', 'local_metric_bindings_sha256',
    'engine_admissions'}
ENGINE_ADMISSION_KEYS = {'schema','kind','proposal_sha256','core_source_sha256','scope','arm','target_updates','refs'}
T2_KEYS = {'prediction_sha256', 'source_result_sha256', 'saved_audit_sha256',
           'ordered_FIT_ids_sha256', 'ordered_query_ids_sha256', 'root_reference_admission_sha256'}


class ContractError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise ContractError(message)


def closed(value, keys, name):
    require(isinstance(value, dict) and set(value) == set(keys), 'Closed schema: ' + name)
    return value


def canonical_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                      allow_nan=False).encode('utf-8')


def digest(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def hash64(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def counter(value):
    return type(value) is int and value >= 0


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def ids_sha(ids):
    return hashlib.sha256('\n'.join(map(str, ids)).encode('utf-8')).hexdigest()


def ref(value, name='artifact', verify=False):
    closed(value, {'path', 'sha256'}, name)
    require(isinstance(value['path'], str) and value['path'] and hash64(value['sha256']), name + ' reference')
    if verify:
        path = Path(value['path'])
        require(path.is_file() and not path.is_symlink() and file_sha(path) == value['sha256'], name + ' bytes')
    return value


def capsule_ref(value, name):
    closed(value, {'path', 'manifest_sha256'}, name)
    require(isinstance(value['path'], str) and value['path'] and hash64(value['manifest_sha256']), name + ' reference')


def hash_map(value, keys, name):
    closed(value, keys, name)
    require(all(hash64(v) for v in value.values()), name + ' SHA256 identities')


def chain_id(scope, arm):
    require(scope in SCOPES and arm in ARMS, 'Unadmitted scope or arm')
    return scope + '__' + arm


def parent_arm(arm):
    require(arm in ARMS, 'Unadmitted arm')
    return 'marginal_ssl_frozen' if arm.startswith('marginal_') else 'identity_ssl_frozen'


def parent_key(scope, arm):
    require(scope in SCOPES and arm in PARENT_ARMS, 'Unadmitted parent')
    return scope + '__' + arm


def model_scope_projection(contract):
    return {scope:dict({k:contract['scopes'][scope][k] for k in
                       ('FIT_features_sha256','FIT_targets_sha256','ordered_FIT_ids_sha256')},
        parents={a:{'checkpoint_sha256':contract['parents'][parent_key(scope,a)]['checkpoint']['sha256'],
                    'complete_state_sha256':contract['parents'][parent_key(scope,a)]['complete_state_sha256']}
                 for a in PARENT_ARMS}) for scope in SCOPES}


def model_training_projection(contract):
    return {'study_binding':contract['study_binding'],'scopes':model_scope_projection(contract),
            'seeds':contract['seeds'],'initial_states':contract['initial_states'], 'arms':list(ARMS),
            'stage':STAGE,'target_updates':6000,'kind':'scientific_adaptation',
            'total_new_scientific_updates':72000}


def validate_engine_admission(value, scope, arm, study_binding, live_ref, verify=False, expected_projection=None):
    closed(value, ENGINE_ADMISSION_KEYS, 'model owner engine admission')
    require(value['schema']=='supervised_adaptation_admission_v1'
            and value['kind']=='scientific_adaptation' and value['scope']==scope and value['arm']==arm
            and value['proposal_sha256']==PROPOSAL_SHA
            and value['core_source_sha256']==study_binding['model_bundle_sha256']
            and type(value['target_updates']) is int and value['target_updates']==6000, 'Engine admission exact scientific identity')
    closed(value['refs'], {'freeze','study_contract','root_admission','CPU_gate','CUDA_gate'}, 'Model engine admission refs')
    for name,item in value['refs'].items():
        ref(item, 'engine '+name, verify)
    require(value['refs']['root_admission']==live_ref, 'Engine and worker must share actual root admission')
    if verify:
        require(expected_projection is not None, 'Exact nonself model study projection required')
        docs = {name:read_json(item['path']) for name,item in value['refs'].items()}
        for name,doc in docs.items():
            require(doc.get('proposal_sha256')==PROPOSAL_SHA
                    and doc.get('core_source_sha256')==study_binding['model_bundle_sha256'], 'Engine gate exact source/proposal '+name)
        frozen = docs['freeze']; study = docs['study_contract']
        common_view = {'proposal_sha256','core_source_sha256','worker_source_bundle_sha256','worker_freeze',
            'whole_source_freeze_sha256','training_projection_sha256','kind','target_updates',
            'authority_created','new_training_updates','passed_CPU_or_CUDA_gate_created'}
        closed(frozen, common_view|{'schema','source_hashes','old_root_closure_sha256','old_source_freeze_sha256'}, 'nonself mathematical freeze view')
        closed(study, common_view|{'schema','scopes','seeds','arms','stage','inherited_SSL_steps',
                                  'inherited_head_steps','checkpoint_points'}, 'nonself mathematical study view')
        for view in (frozen,study):
            ref(view['worker_freeze'], 'view worker freeze')
            require(view['worker_freeze']['sha256']==study_binding['freeze_sha256']
                    and view['whole_source_freeze_sha256']==study_binding['freeze_sha256']
                    and view['worker_source_bundle_sha256']==study_binding['source_bundle_sha256']
                    and view['training_projection_sha256']==digest(expected_projection)
                    and view['kind']=='scientific_adaptation'
                    and type(view['target_updates']) is int and view['target_updates']==6000
                    and view['authority_created'] is False and type(view['new_training_updates']) is int
                    and view['new_training_updates']==0 and view['passed_CPU_or_CUDA_gate_created'] is False,
                    'Pure view exact source/WholeFREEZE/training projection')
        require(frozen['schema']=='supervised_adaptation_source_freeze_v1'
                and study['schema']=='supervised_adaptation_study_contract_v1'
                and set(frozen['source_hashes'])==WORKER_SOURCES
                and all(hash64(v) for v in frozen['source_hashes'].values())
                and digest(frozen['source_hashes'])==study_binding['source_bundle_sha256']
                and frozen['old_root_closure_sha256']==OLD_CLOSURE_SHA and frozen['old_source_freeze_sha256']==OLD_FREEZE_SHA
                and study['scopes']==expected_projection['scopes'] and study['seeds']==expected_projection['seeds']
                and study['arms']==list(ARMS) and study['stage']==STAGE and study['checkpoint_points']==POINTS
                and type(study['inherited_SSL_steps']) is int and type(study['inherited_head_steps']) is int
                and study['inherited_SSL_steps']==study['inherited_head_steps']==6000,
                'Mathematical views bound to current source, actual parents and exact stage')
        root = docs['root_admission']
        require(root.get('schema')=='supervised_adaptation_root_admission_v1' and root.get('status')=='ADMITTED'
                and root.get('kind')=='scientific_adaptation' and type(root.get('target_updates')) is int
                and root['target_updates']==6000 and root.get('study_binding')==study_binding
                and root.get('scopes')==list(SCOPES) and root.get('arms')==list(ARMS)
                and root.get('permitted_devices')==['cuda:0'], 'Model root exact current scientific stage')
        require(root.get('bound_refs')=={n:r['sha256'] for n,r in value['refs'].items() if n!='root_admission'}, 'Model root exact nonself views and gates')
        for name in ('CPU_gate','CUDA_gate'):
            require(docs[name].get('schema')=='supervised_adaptation_'+name.replace('_gate','')+'_engineering_gate_v1'
                    and docs[name].get('passed') is True, 'Completed current model engineering '+name)


def validate_identity(identity):
    closed(identity, {'pid', 'create_time', 'executable', 'argv', 'argv_sha256'}, 'own process identity')
    require(counter(identity['pid']) and identity['pid'] > 0 and finite(identity['create_time'])
            and identity['create_time'] > 0, 'Own PID/create time')
    require(isinstance(identity['executable'], str) and identity['executable']
            and isinstance(identity['argv'], list) and all(isinstance(v, str) for v in identity['argv']), 'Own executable/argv')
    require(identity['argv_sha256'] == digest(identity['argv']), 'Exact argv digest')


def validate_parent(p, scope, expected_arm, seed, scope_binding):
    closed(p, PARENT_KEYS, 'parent binding')
    for k in ('result', 'saved_audit', 'checkpoint'):
        ref(p[k], 'parent ' + k)
    require(hash64(p['complete_state_sha256']), 'Parent complete state')
    require(p['parent_arm'] == expected_arm and p['seed'] == seed
            and type(p['seed']) is int, 'Exact parent arm and seed')
    require(type(p['inherited_SSL_steps']) is int and type(p['inherited_head_steps']) is int
            and p['inherited_SSL_steps'] == p['inherited_head_steps'] == 6000, 'Fixed ancestor SSL6000/head6000')
    require(isinstance(p['original_study_binding'], dict)
            and p['original_study_binding'].get('freeze_sha256') == OLD_FREEZE_SHA
            and all(hash64(v) for v in p['original_study_binding'].values()), 'Original ancestor freeze')
    hash_map(p['original_scope_binding'], SCOPE_KEYS, 'original scope')
    require(p['original_scope_binding'] == scope_binding, 'Parent FIT and query identity changed')
    require(isinstance(p['source_hashes'], dict) and p['source_hashes']
            and all(hash64(v) for v in p['source_hashes'].values()), 'Ancestor source hashes')


def validate_parent_artifacts(p, scope):
    for k in ('result','saved_audit','checkpoint'):
        ref(p[k], 'parent '+k, True)
    result = read_json(p['result']['path']); audit = read_json(p['saved_audit']['path'])
    require(result.get('schema')=='feature_stage_worker_receipt_v1'
            and result.get('status')=='completed' and result.get('stage')=='head'
            and result.get('arm')==p['parent_arm'] and result.get('scope')==scope
            and type(result.get('stage_completed_steps')) is int and result['stage_completed_steps']==6000
            and result.get('seed')==p['seed'] and result.get('study_binding')==p['original_study_binding']
            and result.get('scope_binding')==p['original_scope_binding']
            and result.get('source_hashes')==p['source_hashes'], 'Parent receipt exact terminal/source/scope')
    terminal = result.get('terminal_checkpoint',{})
    require(terminal.get('sha256')==p['checkpoint']['sha256']
            and terminal.get('complete_state_sha256')==p['complete_state_sha256'], 'Parent terminal state reference')
    require(audit.get('schema')=='feature_stage_saved_audit_v1' and audit.get('passed') is True
            and type(audit.get('optimizer_updates')) is int and audit['optimizer_updates']==0
            and audit.get('query_truth_physically_absent') is True
            and audit.get('worker_receipt_sha256')==p['result']['sha256']
            and audit.get('terminal_checkpoint_sha256')==p['checkpoint']['sha256']
            and audit.get('complete_state_sha256')==p['complete_state_sha256'], 'Parent actual saved proof')


def validate_study(contract, verify_files=True):
    closed(contract, CONTRACT_KEYS, 'study contract')
    require(contract['schema'] == 'warm_adaptation_study_contract_v1', 'Study schema')
    require(type(contract['simulation_only']) is bool, 'Explicit simulation mode')
    b = contract['study_binding']
    hash_map(b, STUDY_KEYS, 'study binding')
    require(b['proposal_sha256'] == PROPOSAL_SHA and b['old_root_closure_sha256'] == OLD_CLOSURE_SHA
            and b['old_source_freeze_sha256'] == OLD_FREEZE_SHA
            and b['raw_coordinate_amendment_sha256'] == '04ef3a782073c6b993af44a115e5a12b69831e120811e1a422492c1728e74c45', 'Exact proposal and ancestor closure/freeze/raw coordinates')
    closed(contract['scopes'], SCOPES, 'three scopes')
    closed(contract['seeds'], SCOPES, 'three seeds')
    require(all(type(v) is int for v in contract['seeds'].values()), 'Frozen integer seeds')
    require(type(contract['max_workers']) is int and 1 <= contract['max_workers'] <= 8
            and type(contract['threads_per_worker']) is int and contract['threads_per_worker'] == 2, 'Resource cap')
    require(isinstance(contract['runtime_output_root'], str) and contract['runtime_output_root'], 'Own output root')
    require(hash64(contract['local_metric_bindings_sha256']), 'Local-only metric binding identity')
    closed(contract['source_files'], WORKER_SOURCES, 'Six overall worker sources')
    for name, item in contract['source_files'].items():
        require(isinstance(name, str) and '/' not in name and '\\' not in name, 'Canonical source basename')
        ref(item, 'source ' + name, verify_files)
    hashes = {n:r['sha256'] for n,r in contract['source_files'].items()}
    require(digest(hashes) == b['source_bundle_sha256'], 'Overall source bundle drift')
    require({'feature_model.py', 'adaptation_engine.py'} <= set(hashes), 'Mathematical two-source bundle')
    require(digest({n:hashes[n] for n in ('feature_model.py', 'adaptation_engine.py')}) == b['model_bundle_sha256'], 'Mathematical bundle drift')
    closed(contract['controller_source_files'], {'control_schema.py','adaptation_controller.py','local_scorer.py'}, 'Controller source files')
    for name,item in contract['controller_source_files'].items():
        ref(item, 'controller '+name, verify_files)
        if verify_files:
            require(file_sha(Path(__file__).resolve().parent/name) == item['sha256'], 'Executing controller source drift '+name)
    for name in ('environment_contract', 'proposal', 'old_root_closure'):
        ref(contract[name], name, verify_files)
    require(contract['environment_contract']['sha256'] == b['environment_sha256']
            and contract['proposal']['sha256'] == PROPOSAL_SHA
            and contract['old_root_closure']['sha256'] == OLD_CLOSURE_SHA, 'Document identity drift')
    expected_parents = {parent_key(s,a) for s in SCOPES for a in PARENT_ARMS}
    closed(contract['parents'], expected_parents, 'six parents')
    closed(contract['initial_states'], expected_parents, 'six admitted transition states')
    closed(contract['engine_admissions'], {chain_id(s,a) for s in SCOPES for a in ARMS}, 'twelve engine admissions')
    closed(contract['stage_capsules'], expected_parents, 'FIT-only parent capsules')
    closed(contract['audit_capsules'], expected_parents, 'separate parent query decode capsules')
    closed(contract['T2_reference_bindings'], SCOPES, 'same-FIT T2 bindings')
    for s in SCOPES:
        hash_map(contract['scopes'][s], SCOPE_KEYS, 'scope')
        hash_map(contract['T2_reference_bindings'][s], T2_KEYS, 'T2 reference')
        for id_key in ('ordered_FIT_ids_sha256', 'ordered_query_ids_sha256'):
            require(contract['T2_reference_bindings'][s][id_key] == contract['scopes'][s][id_key], 'Same-FIT T2 IDs')
        for a in PARENT_ARMS:
            k = parent_key(s,a)
            capsule_ref(contract['stage_capsules'][k], 'training capsule')
            capsule_ref(contract['audit_capsules'][k], 'audit capsule')
            require(contract['stage_capsules'][k]['path'] != contract['audit_capsules'][k]['path'], 'Separate physical query capsule')
            validate_parent(contract['parents'][k], s, a, contract['seeds'][s], contract['scopes'][s])
            if verify_files:
                validate_parent_artifacts(contract['parents'][k],s)
            hash_map(contract['initial_states'][k], INITIAL_KEYS, 'transition initial state')
        require(contract['initial_states'][parent_key(s,PARENT_ARMS[0])]['row_rng_sha256']
                == contract['initial_states'][parent_key(s,PARENT_ARMS[1])]['row_rng_sha256'], 'Paired fold row RNG differs')
    if not contract['simulation_only']:
        for name in ('future_freeze', 'parent_transition_admission', 'root_live_admission'):
            ref(contract[name], name, True)
        require(contract['future_freeze']['sha256'] == b['freeze_sha256'], 'New actual freeze bytes')
        freeze = read_json(contract['future_freeze']['path'])
        require(freeze.get('schema') == 'warm_adaptation_source_freeze_v1'
                and freeze.get('status') == 'valid' and freeze.get('simulation_only') is False
                and freeze.get('study_binding') == {k:v for k,v in b.items() if k!='freeze_sha256'}
                and freeze.get('total_new_updates') == 72000
                and freeze.get('target_step') == TARGET and freeze.get('checkpoint_points') == POINTS
                and freeze.get('arms') == list(ARMS), 'New freeze fixed stage')
        require(freeze.get('controller_source_hashes') == {n:r['sha256'] for n,r in contract['controller_source_files'].items()}, 'Freeze controller source binding')
        require('root_live_admission' not in freeze and 'engine_admissions' not in freeze,
                'Live/model admissions cannot be embedded in their ancestor freeze')
        for fk,ck in (('parent_bindings','parents'),('initial_state_bindings','initial_states'),
                      ('scopes','scopes'),('seeds','seeds'),('stage_capsules','stage_capsules'),
                      ('audit_capsules','audit_capsules'),('environment_contract','environment_contract')):
            require(freeze.get(fk)==contract[ck], 'Freeze contract drift '+fk)
        proposal = read_json(contract['proposal']['path'])
        entries = {(p['scope'],p['parent_arm']):p for p in proposal['warm_parent_boundaries']}
        for s in SCOPES:
            for a in PARENT_ARMS:
                p = contract['parents'][parent_key(s,a)]; expected = entries[(s,a)]
                require(p['result']['sha256'] == expected['result']['sha256']
                        and p['checkpoint']['sha256'] == expected['local_terminal_checkpoint']['sha256']
                        and p['complete_state_sha256'] == expected['complete_state_sha256_in_original_receipt']
                        and p['saved_audit']['sha256'] == expected['original_saved_audit_sha256_verified_by_root']
                        and p['original_study_binding'] == expected['original_study_binding']
                        and p['original_scope_binding'] == expected['original_scope_binding']
                        and p['seed'] == expected['seed'], 'Proposal fixed parent mismatch')
                for k in ('result','saved_audit','checkpoint'):
                    ref(p[k], 'actual parent '+k, True)
        proof = read_json(contract['parent_transition_admission']['path'])
        require(proof.get('schema') == 'warm_adaptation_parent_transition_admission_v1'
                and proof.get('passed') is True and proof.get('simulation_only') is False
                and proof.get('study_binding') == b and proof.get('parents_sha256') == digest(contract['parents'])
                and proof.get('initial_states') == contract['initial_states'], 'Parent transition proof mismatch')
        require(all(proof.get(k) is True for k in ('all_six_terminal_parents_exact',
                    'head_moments_preserved', 'row_RNG_preserved_and_fold_paired',
                    'reference_cache_exact', 'no_inner_best_parent')), 'Parent transition checks incomplete')
        admission = read_json(contract['root_live_admission']['path'])
        require(admission.get('schema') == 'supervised_adaptation_root_admission_v1'
                and admission.get('status')=='ADMITTED' and admission.get('kind')=='scientific_adaptation'
                and type(admission.get('target_updates')) is int and admission['target_updates']==6000
                and admission.get('scopes')==list(SCOPES) and admission.get('arms')==list(ARMS)
                and admission.get('permitted_devices')==['cuda:0']
                and admission.get('live_launch_authorized') is True and admission.get('simulation_only') is False
                and admission.get('study_binding') == b and admission.get('total_new_updates') == 72000
                and admission.get('parent_transition_admission_sha256') == contract['parent_transition_admission']['sha256']
                and all(admission.get(k) is True for k in ('parent_transition_passed','CPU_engineering_passed',
                     'CUDA_engineering_passed','fresh_saved_decoder_passed','source_packet_environment_passed')), 'New production admission absent')
        for scope in SCOPES:
            for arm in ARMS:
                validate_engine_admission(contract['engine_admissions'][chain_id(scope,arm)],scope,arm,b,
                                          contract['root_live_admission'],True,model_training_projection(contract))
    else:
        require(all(contract[k] is None for k in ('future_freeze','parent_transition_admission','root_live_admission')), 'Simulation has no live authority')
        require(all(v is None for v in contract['engine_admissions'].values()), 'Synthetic engine admissions cannot become live')
    return contract


def validate_intent(intent, contract=None):
    closed(intent, INTENT_KEYS, 'worker intent')
    require(intent['schema'] == 'warm_adaptation_launch_intent_v1' and type(intent['simulation_only']) is bool, 'Intent schema/mode')
    require(intent['chain_id'] == chain_id(intent['scope'],intent['arm']) and intent['stage'] == STAGE, 'Intent branch')
    require(type(intent['seed']) is int and type(intent['start_step']) is int and type(intent['target_step']) is int
            and intent['start_step'] == 0 and intent['target_step'] == TARGET
            and intent['checkpoint_points'] == POINTS, 'Fixed new stage 0 to 6000')
    require(type(intent['threads']) is int and intent['threads'] == 2, 'Two threads')
    hash_map(intent['study_binding'], STUDY_KEYS, 'intent study')
    require(intent['study_binding']['proposal_sha256'] == PROPOSAL_SHA
            and intent['study_binding']['old_root_closure_sha256'] == OLD_CLOSURE_SHA
            and intent['study_binding']['old_source_freeze_sha256'] == OLD_FREEZE_SHA, 'Intent immutable ancestors')
    hash_map(intent['scope_binding'], SCOPE_KEYS, 'intent scope')
    validate_parent(intent['parent_binding'], intent['scope'], parent_arm(intent['arm']), intent['seed'], intent['scope_binding'])
    hash_map(intent['initial_state_binding'], INITIAL_KEYS, 'intent initial state')
    capsule_ref(intent['stage_capsule'], 'intent training capsule')
    capsule_ref(intent['audit_capsule'], 'intent decode capsule')
    require(intent['stage_capsule']['path'] != intent['audit_capsule']['path'], 'Physical query separation')
    ref(intent['environment_contract'], 'intent environment')
    require(intent['environment_contract']['sha256'] == intent['study_binding']['environment_sha256'], 'Intent environment binding')
    require(isinstance(intent['output_dir'], str) and intent['output_dir'], 'Unique worker output')
    if intent['simulation_only']:
        require(intent['root_live_admission'] is None and intent['engine_admission'] is None, 'Synthetic intent has no production authority')
    else:
        ref(intent['root_live_admission'], 'intent root admission')
        validate_engine_admission(intent['engine_admission'],intent['scope'],intent['arm'],intent['study_binding'],intent['root_live_admission'])
    if contract is not None:
        k = parent_key(intent['scope'],parent_arm(intent['arm']))
        for name, expected in (('simulation_only',contract['simulation_only']),('study_binding',contract['study_binding']),
                ('scope_binding',contract['scopes'][intent['scope']]),('seed',contract['seeds'][intent['scope']]),
                ('parent_binding',contract['parents'][k]),('initial_state_binding',contract['initial_states'][k]),
                ('stage_capsule',contract['stage_capsules'][k]),('audit_capsule',contract['audit_capsules'][k]),
                ('environment_contract',contract['environment_contract']),
                ('root_live_admission',contract['root_live_admission']),
                ('engine_admission',contract['engine_admissions'][intent['chain_id']])):
            require(intent[name] == expected, 'Intent contract drift: '+name)
    return intent


def checkpoint_record(record):
    closed(record, {'step','checkpoint','FIT_decode','statistics'}, 'checkpoint record')
    require(type(record['step']) is int and record['step'] in POINTS, 'Admitted saved point')
    c = record['checkpoint']
    closed(c, {'path','sha256','complete_state_sha256'}, 'complete checkpoint')
    ref({k:c[k] for k in ('path','sha256')}, 'checkpoint')
    require(hash64(c['complete_state_sha256']), 'Complete state digest')
    ref(record['FIT_decode'], 'FIT-only decode')
    ref(record['statistics'], 'FIT-only statistics')


def validate_worker_receipt(intent, result):
    validate_intent(intent)
    closed(result, RESULT_KEYS, 'worker receipt')
    require(result['schema'] == 'warm_adaptation_worker_receipt_v1' and result['status'] == 'completed', 'Only complete scientific stage')
    require(type(result['simulation_only']) is bool, 'Worker explicit simulation flag')
    require(result['intent_sha256'] == digest(intent), 'Worker exact intent')
    for k in COMMON_KEYS:
        require(result[k] == intent[k], 'Worker identity drift: '+k)
    for k, expected in (('start_step',0),('stage_completed_steps',6000),('segment_updates',6000),
                        ('backward_calls',6000),('optimizer_steps',6000),('inherited_SSL_steps',6000),
                        ('inherited_head_steps',6000),('ancestry_completed_steps',18000)):
        require(type(result[k]) is int and result[k] == expected, 'Actual and ancestral clocks: '+k)
    require(finite(result['elapsed_seconds']) and result['elapsed_seconds'] >= 0, 'Measured cost')
    validate_identity(result['identity'])
    require(isinstance(result['source_hashes'], dict) and result['source_hashes']
            and set(result['source_hashes'])==WORKER_SOURCES
            and all(hash64(v) for v in result['source_hashes'].values())
            and digest(result['source_hashes']) == intent['study_binding']['source_bundle_sha256'], 'Worker overall source hashes')
    require(result['query_truth_physically_absent'] is True and result['query_features_physically_absent'] is True
            and result['query_metrics_computed'] is False and result['prediction'] is None and result['score'] is None
            and result['engineering_only'] is False and result['automatic_retry'] is False, 'FIT-only scientific worker boundary')
    ref(result['scalar_trace'], 'FIT-only scalar trace')
    require(isinstance(result['checkpoint_records'], list)
            and [r.get('step') for r in result['checkpoint_records']] == POINTS, 'Every fixed saved point')
    for r in result['checkpoint_records']:
        checkpoint_record(r)
    require(result['terminal_checkpoint']==result['checkpoint_records'][-1]['checkpoint'], 'Terminal is actual fixed6000 saved state')
    return TARGET


def validate_saved_audit(intent, result, result_sha, audit):
    validate_worker_receipt(intent,result)
    closed(audit, AUDIT_KEYS, 'saved audit')
    require(audit['schema'] == 'warm_adaptation_saved_audit_v1' and audit['passed'] is True, 'Passed saved audit')
    require(type(audit['simulation_only']) is bool, 'Audit explicit simulation flag')
    for k in COMMON_KEYS:
        require(audit[k] == intent[k], 'Audit identity drift: '+k)
    require(audit['intent_sha256'] == digest(intent) and hash64(result_sha)
            and audit['worker_receipt_sha256'] == result_sha, 'Audit receipt bytes/intent')
    require(type(audit['stage_completed_steps']) is int and audit['stage_completed_steps'] == TARGET
            and type(audit['optimizer_updates']) is int and audit['optimizer_updates'] == 0
            and type(audit['backward_calls']) is int and audit['backward_calls'] == 0, 'Zero-update full endpoint audit')
    validate_identity(audit['identity'])
    require((audit['identity']['pid'],audit['identity']['create_time']) !=
            (result['identity']['pid'],result['identity']['create_time']), 'Saved decoder must be a fresh process')
    require(all(audit[k] is True for k in AUDIT_FLAGS), 'All saved points/source/state audits required')
    require(isinstance(audit['saved_points'], list) and [p.get('step') for p in audit['saved_points']] == POINTS, 'Audit every saved point')
    for p,r in zip(audit['saved_points'],result['checkpoint_records']):
        closed(p, {'step','checkpoint_sha256','complete_state_sha256','FIT_decode_sha256',
                   'statistics_sha256','query_prediction'}, 'saved point proof')
        require(p['checkpoint_sha256'] == r['checkpoint']['sha256']
                and p['complete_state_sha256'] == r['checkpoint']['complete_state_sha256']
                and p['FIT_decode_sha256'] == r['FIT_decode']['sha256']
                and p['statistics_sha256'] == r['statistics']['sha256'], 'Saved point exact bound artifacts')
        q = p['query_prediction']
        closed(q, {'path','sha256','ordered_query_ids_sha256'}, 'independent query prediction')
        ref({k:q[k] for k in ('path','sha256')}, 'query prediction')
        require(q['ordered_query_ids_sha256'] == intent['scope_binding']['ordered_query_ids_sha256'], 'Query IDs exact')
    return audit


def read_json(path):
    def pairs(items):
        out = {}
        for k,v in items:
            require(k not in out, 'Duplicate JSON key: '+k)
            out[k] = v
        return out
    def constant(value):
        raise ContractError('Nonfinite JSON literal '+value)
    return json.loads(Path(path).read_text(encoding='utf-8-sig'), object_pairs_hook=pairs, parse_constant=constant)

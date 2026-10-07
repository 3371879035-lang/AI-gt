"""Root provenance/array verification; no fitting, inference, query truth or remote access."""
from pathlib import Path
import datetime
import hashlib
import json
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
import torch
torch.set_num_threads(1)

HERE = Path(__file__).resolve().parent
OLD = Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003\matched_controls_v2')
OUT = HERE / 'root_T2_references_v1'
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def ids_sha(ids):
    return hashlib.sha256('\n'.join(map(str, ids)).encode()).hexdigest()
def array_sha(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode() + repr(a.shape).encode() + a.tobytes()).hexdigest()
def ref(p):
    return {'path': str(p), 'sha256': sha(p)}
def write_new(p, body):
    with p.open('x', encoding='utf-8') as f:
        json.dump(body, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')

contract_path = OLD / 'WINDOWS_T2_CONTRACT.json'
assert sha(contract_path) == '690e95a693935f688ff04745ba8dbe758d867359cd876626c445e9600b0b8502'
contract = read(contract_path)
foundation_path = OLD / 'ROOT_COLD_T2_FOUNDATION_REVIEW.json'
foundation = read(foundation_path)
assert foundation['sameFIT_cold_T2_parent_foundation_complete']
assert foundation['all_three_fresh_process_saved_decoders_exact']
assert foundation['actual_source_neural_updates'] == 33840
assert foundation['W07_or_C063_strong_control_rebuilt'] is False
amendment_path = HERE / 'RAW_COORDINATE_AMENDMENT.json'
assert sha(amendment_path) == '04ef3a782073c6b993af44a115e5a12b69831e120811e1a422492c1728e74c45'
amendment = read(amendment_path)
assert not OUT.exists(), 'Never overwrite a prior admission'
verified = []
for i in range(3):
    scope = f'repeat_f{i}_inner'
    fold = OLD / 'cold_t2_windows_run_v1' / f'fold{i}'
    capsule = fold / 'private_capsule'
    trained = capsule / 'trained' / f'fold{i}'
    completion_path = fold / 'COMPLETED.json'
    completion = read(completion_path)
    assert completion['status'] == 'complete_fixed_source_fit_and_saved_replay'
    assert completion['actual_adamw_updates'] == 11280
    assert completion['query_truth_numerically_available'] is False
    assert completion['contract_sha256'] == sha(contract_path)
    trained_scope_path = trained / 'TRAINED_SCOPE.json'
    replay_path = trained / 'REPLAY_REPORT.json'
    assert sha(trained_scope_path) == completion['trained_scope_sha256']
    assert sha(replay_path) == completion['replay_report_sha256']
    trained_scope, replay = read(trained_scope_path), read(replay_path)
    role = contract['exact_roles'][i]
    assert role['scope'] == scope and trained_scope['required_scope'] == role and replay['exact_scope'] == role
    assert trained_scope['archived_fitted_states_loaded'] is False
    assert trained_scope['actual_query_truth_available'] is False
    assert replay['status'] == 'pass' and replay['no_fit_during_replay']
    assert replay['query_truth_physically_absent'] and replay['deterministic_saved_replay_bitwise']
    audit_path = OLD / 'cold_t2_windows_saved_audit_v1' / f'fold{i}' / 'AUDIT_COMPLETED.json'
    audit = read(audit_path)
    assert audit['passed'] and audit['fresh_process_saved_prediction_exact'] and audit['exact_scope'] == role
    assert audit['actual_optimizer_updates'] == 0 and audit['old_weights_used'] is False
    assert audit['query_truth_physically_absent'] and audit['original_artifacts_and_receipts_unchanged']
    manifest_path = trained / 'models' / 'ARTIFACT_MANIFEST.json'
    assert sha(manifest_path) == trained_scope['model_manifest_sha256'] == audit['model_manifest_sha256']
    model_manifest = read(manifest_path)
    for name, expected in model_manifest['models'].items():
        assert sha(trained / 'models' / name) == expected
    for name, expected in model_manifest['sources'].items():
        assert sha(capsule / 'source' / 'canonical' / name) == expected
    for name, expected in contract['capsule_files'].items():
        if name.startswith(f'fold{i}/') or name.startswith('source/'):
            assert sha(capsule / name) == expected
    fit_path = capsule / f'fold{i}' / 'FIT.npz'
    query_path = capsule / f'fold{i}' / 'QUERY_FEATURES_ONLY.npz'
    old_pred_path = trained / 'QUERY_T2_PREDICTIONS.npz'
    assert sha(fit_path) == trained_scope['FIT_packet_sha256']
    assert sha(old_pred_path) == replay['prediction_sha256'] == audit['prediction_sha256']
    assert sha(old_pred_path) == foundation['rows'][i]['saved_prediction_sha256']
    assert sha(audit_path) == foundation['rows'][i]['fresh_process_audit_sha256']
    raw_ref = amendment['separated_packets'][scope]
    assert sha(raw_ref['path']) == raw_ref['sha256']
    raw_manifest = read(raw_ref['path'])
    packets = {}
    for kind in ('features', 'targets', 'query'):
        r = raw_manifest['files'][kind]
        assert sha(r['path']) == r['sha256']
        packets[kind] = torch.load(r['path'], map_location='cpu', weights_only=True)
    feature, targets, query = packets['features'], packets['targets'], packets['query']
    with np.load(fit_path, allow_pickle=False) as f:
        assert set(f.files) == {'X', 'y', 'ids', 'names'}
        assert f['ids'].tolist() == feature['fit_ids'] == targets['fit_ids']
        assert f['names'].tolist() == feature['feature_names']
        assert np.array_equal(f['y'], targets['fit_y_physical'].numpy())
        assert np.array_equal(f['X'][:, :21], feature['raw_fit_x22'].numpy()[:, :21])
        assert np.array_equal(f['X'][:, 21] - 1, feature['raw_fit_x22'].numpy()[:, 21])
    with np.load(query_path, allow_pickle=False) as f:
        assert set(f.files) == {'X', 'ids', 'names'}
        assert f['ids'].tolist() == query['query_ids']
        assert np.array_equal(f['X'][:, :21], query['raw_query_x22'].numpy()[:, :21])
        assert np.array_equal(f['X'][:, 21] - 1, query['raw_query_x22'].numpy()[:, 21])
    assert ids_sha(feature['fit_ids']) == role['fit_ids_sha256']
    assert ids_sha(query['query_ids']) == role['query_ids_sha256']
    assert not set(feature['fit_ids']).intersection(query['query_ids'])
    with np.load(old_pred_path, allow_pickle=False) as f:
        assert set(f.files) == {'query_ids', 'T2'}
        ids, prediction = f['query_ids'].copy(), f['T2'].copy()
    assert ids.tolist() == query['query_ids'] and prediction.shape == (368, 2)
    assert np.isfinite(prediction).all() and (prediction > 0).all()
    verified.append(dict(scope=scope, ids=ids, prediction=prediction, old_prediction=ref(old_pred_path),
        source_result=ref(completion_path), saved_audit=ref(audit_path), model_manifest=ref(manifest_path),
        trained_scope=ref(trained_scope_path), source_replay=ref(replay_path), scope_manifest=raw_ref,
        ordered_FIT_ids_sha256=role['fit_ids_sha256'], ordered_query_ids_sha256=role['query_ids_sha256']))

# Only after all three actual references pass, emit new schema adapters.
OUT.mkdir()
records, bindings = {}, {}
for row in verified:
    scope = row['scope']
    output = OUT / scope
    output.mkdir()
    pred_path = output / 'T2_prediction.npz'
    with pred_path.open('xb') as f:
        np.savez_compressed(f, query_ids=row['ids'], prediction=row['prediction'])
    with np.load(pred_path, allow_pickle=False) as f:
        assert np.array_equal(f['query_ids'], row['ids']) and np.array_equal(f['prediction'], row['prediction'])
    binding = dict(prediction_sha256=sha(pred_path), source_result_sha256=row['source_result']['sha256'],
        saved_audit_sha256=row['saved_audit']['sha256'], ordered_FIT_ids_sha256=row['ordered_FIT_ids_sha256'],
        ordered_query_ids_sha256=row['ordered_query_ids_sha256'])
    proof_path = output / 'ROOT_REFERENCE_ADMISSION.json'
    proof = dict(schema='feature_actual_sameFIT_T2_reference_admission_v1', simulation_only=False, scope=scope,
        reference_binding=binding, actual_same_FIT_T2=True, saved_source_recipe_ID_audit_passed=True,
        source_recipe_version_sha256=sha(contract_path), reference_role='matched source-faithful cold T2 foundation, not W07/C063 strong parent',
        complete_model_source_manifest_hashes_checked=True,
        same_ordered_RAW21_and_FIT_targets_exact=True, same_ordered_query_RAW21_exact=True,
        explicit_category_mapping='cold T2 official spout1/2; new raw features spout_no_minus_1',
        original_prediction=row['old_prediction'], source_result=row['source_result'], saved_audit=row['saved_audit'],
        model_manifest=row['model_manifest'], trained_scope=row['trained_scope'], source_replay=row['source_replay'],
        current_raw_scope_manifest=row['scope_manifest'], original_prediction_tensor_sha256=array_sha(row['prediction']),
        schema_adapter_prediction_tensor_sha256=array_sha(row['prediction']), schema_adapter_array_byteexact=True,
        old_predictions_not_used_as_training_supervision=True, reference_model_retrained=False,
        actual_new_optimizer_updates=0, model_inferences=0, query_truth_read=False, remote_calls=0,
        independent_noise_calibrated=False, development_inner_reused=True,
        foundation_root_closure=ref(foundation_path), root_verifier_source_sha256=sha(__file__))
    write_new(proof_path, proof)
    records[scope] = dict(prediction=ref(pred_path), source_result=row['source_result'], saved_audit=row['saved_audit'],
        root_reference_admission=ref(proof_path))
    bindings[scope] = binding
write_new(OUT / 'REFERENCE_RECORDS.json', records)
write_new(OUT / 'T2_REFERENCE_BINDINGS.json', bindings)
write_new(OUT / 'ROOT_REFERENCE_DELIVERY.json', dict(schema='root_three_actual_T2_reference_delivery_v1', passed=True,
    scopes=list(records), reference_records=ref(OUT / 'REFERENCE_RECORDS.json'), T2_reference_bindings=ref(OUT / 'T2_REFERENCE_BINDINGS.json'),
    actual_new_training_or_inference_updates=0, query_truth_read=False, remote_calls=0,
    verifier_source_sha256=sha(__file__), reference_role='actual matched cold T2, no W07/C063 promotion claim',
    completed_at_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat()))
print(json.dumps({'passed': True, 'delivery': str(OUT / 'ROOT_REFERENCE_DELIVERY.json'),
    'delivery_sha256': sha(OUT / 'ROOT_REFERENCE_DELIVERY.json'), 'new_updates': 0, 'query_truth_read': False}, ensure_ascii=False))

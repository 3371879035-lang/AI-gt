"""Match query teacher capacity to the excluding OOF teacher representation.

The teacher fitted to all current training rows remains the deployment parent.
Only the residual learner's query representation changes: it averages contrasts
from the three already fitted inner teachers, each normalized to its own lawful
calibrated parent. This tests training-size mismatch, not a proven explanation.
"""
from pathlib import Path
import importlib.util
import sys
import time
import numpy as np
import runner
from nested_w07_worker import validate_trace


def calibrated_origin(matrix, roles, shift):
    base7, top16 = roles['base6'], roles['top16']
    if len(base7) != 7 or len(top16) != 16 or max(base7+top16) >= 19:
        raise ValueError('Actual W07 member role contract differs')
    raw = 0.5*(0.7*matrix[:,-1]+0.3*matrix[:,base7].mean(axis=1)) + 0.5*matrix[:,top16].mean(axis=1)
    return raw - float(shift)


def assemble_capacity_matched(arrays, original, trace, replay):
    out = {k: original[k].copy() for k in
           ('selection_train_oof', 'selection_valid', 'outer_train_oof', 'outer_valid')}
    outer_query = set(arrays['valid_idx'].tolist())
    selection_fit = set(arrays['selection_train_idx'].tolist())
    for training_stage, query_stage, query_key in (
        ('selection_train_oof', 'selection_valid', 'selection_valid_idx'),
        ('outer_train_oof', 'outer_valid', 'valid_idx')):
        records = [v for v in trace if v['stage'].startswith(training_stage + '/')]
        if len(records) != 3:
            raise ValueError('Expected three existing excluding teachers')
        query = np.asarray(arrays[query_key], int)
        contrasts = []
        for record in records:
            fit = np.asarray(record['fit_idx'], int)
            if np.intersect1d(fit, query).size or set(fit) & outer_query:
                raise ValueError('Capacity replay teacher contains query')
            if training_stage.startswith('selection') and not set(fit) <= selection_fit:
                raise ValueError('Capacity selection teacher contains selection query')
            matrix, origin = replay(record, query)
            matrix, origin = np.asarray(matrix), np.asarray(origin)
            if matrix.shape != (len(query), 20) or origin.shape != (len(query),):
                raise ValueError('Wrong capacity representation shape')
            if not np.isfinite(matrix).all() or not np.isfinite(origin).all() or (origin <= 0).any():
                raise ValueError('Invalid replayed functions')
            contrasts.append((matrix - origin[:, None]) / origin[:, None])
        out[query_stage] = np.mean(contrasts, axis=0)
    return out


def run(path):
    started = time.monotonic()
    job = runner.read(path); root = Path(job['root']); source = Path(job['source_dir'])
    for name, expected in job['source_files'].items():
        if runner.sha(source / name) != expected:
            raise ValueError('Frozen preparation source changed')
        if name == 'baseline_protocol.py' or name.startswith('parent_engine/'):
            if runner.sha(root / name) != expected:
                raise ValueError('Cached teacher dependency changed')
    fold = job['folds'][0]
    if len(job['folds']) != 1:
        raise ValueError('One preparation per fold')
    if runner.sha(fold['parent_path']) != fold['parent_hash'] or runner.sha(fold['metadata_path']) != fold['metadata_hash']:
        raise ValueError('Parent bundle changed')
    with np.load(fold['parent_path'], allow_pickle=False) as z:
        arrays = {k: z[k].copy() for k in z.files}
    metadata = runner.read(fold['metadata_path']); audit = validate_trace(metadata, arrays)
    original_dir = root / 'data/expert_features' / fold['id']
    original_meta = runner.read(original_dir / 'metadata.json')
    if original_meta['parent_prediction_sha256'] != fold['parent_hash'] or runner.sha(original_dir / 'features.npz') != original_meta['feature_sha256']:
        raise ValueError('Original feature bundle changed')
    with np.load(original_dir / 'features.npz', allow_pickle=False) as z:
        original = {k: z[k].copy() for k in z.files}
    for key in ('selection_train_idx', 'selection_valid_idx', 'train_idx', 'valid_idx'):
        if not np.array_equal(original[key], arrays[key]):
            raise ValueError('Original feature row ordering differs')
    spec = importlib.util.spec_from_file_location('_steel2_capacity_protocol', root / 'baseline_protocol.py')
    protocol = importlib.util.module_from_spec(spec); spec.loader.exec_module(protocol)
    import torch
    import pandas as pd
    torch.set_num_threads(1)
    x, _, ids, names, _ = protocol.load_dataset()
    recipe = protocol.w07_recipe(); six = [260927,260928,260931,260932,260933,260934]
    canonical_source, _ = protocol.canonical().source_contract()
    runtime = protocol.module('_night1001_t2_runtime', canonical_source / 'runtime.py')
    expected_core = (canonical_source / 'source/work/v20y_final_20260926/core.py').resolve()
    if 'core' in sys.modules and Path(sys.modules['core'].__file__).resolve() != expected_core:
        raise RuntimeError('Conflicting canonical source origin')
    stages = []
    def replay(record, query):
        from worker import check_time
        check_time(root)
        fit = np.asarray(record['fit_idx'], int)
        old_query = np.asarray(record['eval_idx'], int)
        directory, canonical_meta = protocol._canonical_fit(fit, old_query, build=False)
        detail = record['detail']
        if canonical_meta['identity'] != detail['outer_fit']['canonical_fit']['identity'] or not np.array_equal(detail['calibration_fit_idx'], fit) or detail['full_data_calibration_used']:
            raise ValueError('Inner teacher/calibration origin differs')
        frame = pd.DataFrame(x[query], columns=names.tolist()); frame.insert(0, 'sample_id', ids[query])
        _, parts = runtime.predict_frame(frame, models=directory/'models', return_parts=True)
        members = []; hashes = []
        for member in recipe['members']:
            check_time(root)
            if 'rebuilt_job' in member:
                pred, info = protocol._member_predict(recipe['jobs'][member['rebuilt_job']], fit, query, build=False)
                if not np.array_equal(info['fit_idx'], fit) or info['evaluation_labels_used']:
                    raise ValueError('Member contains held-out supervision')
                hashes.append(info['weights_sha256'])
            else:
                pred = parts['expert_times'][six.index(member['seed'])]
            members.append(pred)
        matrix = np.column_stack(members + [parts['actual_baseline_time']])
        # Exactly the original W07 composition, with this inner teacher's
        # recorded fit-only OOF calibration, never a whole-data level shift.
        # Membership comes from actual indexed recipe roles, including the
        # expert used in both roles; never deduplicate the two role averages.
        origin = calibrated_origin(matrix, recipe['roles'], detail['calibration_shift_minutes'])
        stages.append({'stage':record['stage'], 'fit_rows':len(fit), 'query_rows':len(query),
                       'fit_indices_sha256':protocol.fingerprint(fit.tolist()), 'query_indices_sha256':protocol.fingerprint(query.tolist()),
                       'canonical_identity':canonical_meta['identity'], 'member_weights_sha256':hashes,
                       'calibration_shift_minutes':detail['calibration_shift_minutes'], 'fit_local_cached_models_only':True})
        return matrix, origin
    features = assemble_capacity_matched(arrays, original, metadata['fit_trace'], replay)
    artifact = root / 'artifacts' / job['job_id']; artifact.mkdir(parents=True, exist_ok=True)
    npz = artifact / 'features.npz'
    np.savez_compressed(npz, **features, **{k:arrays[k] for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')}, names=original['names'])
    done = {'job_id':job['job_id'], 'status':'completed', 'kind':'capacity_matched_functional_feature_preparation',
            'fold':fold['id'], 'feature_path':str(npz), 'feature_sha256':runner.sha(npz), 'source_hash':job['source_hash'],
            'parent_recipe_hash':metadata['parent_recipe_hash'], 'parent_prediction_sha256':fold['parent_hash'],
            'audit':audit, 'stages':stages, 'dimensions':20, 'original_feature_sha256':original_meta['feature_sha256'],
            'training_representation_unchanged':True, 'query_uses_three_inner_teachers':True,
            'query_ensemble_variance_not_identical_to_one_OOF_teacher':True, 'not_candidate_performance':True,
            'deployment_models_used':False, 'query_labels_used':False, 'wall_seconds':time.monotonic()-started,
            'finished_at':runner.now().isoformat()}
    runner.save(artifact/'DONE.json', done)
    print(__import__('json').dumps(done, ensure_ascii=False), flush=True)

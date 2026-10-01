"""Build missing lawful nested W07 teacher outputs in the isolated workspace.

Existing W07 validation references contain only outer query predictions. They
cannot be substituted for training/selection OOF teachers. This worker rebuilds
all eight nested calls, each with its own training-only OOF calibration.
"""
from pathlib import Path
import importlib.util
import json
import time
import functools
import numpy as np
import runner


def validate_trace(metadata, arrays):
    outer = set(arrays['train_idx'].tolist()); query = set(arrays['valid_idx'].tolist())
    selection = set(arrays['selection_train_idx'].tolist())
    if outer & query: raise ValueError('Outer row overlap')
    if set(arrays['selection_valid_idx'].tolist()) & selection: raise ValueError('Selection row overlap')
    if selection | set(arrays['selection_valid_idx'].tolist()) != outer: raise ValueError('Selection does not partition training')
    for record in metadata['fit_trace']:
        fit, evaluation = set(record['fit_idx']), set(record['eval_idx'])
        if fit & evaluation or not fit <= outer or fit & query: raise ValueError('Teacher fit leaked query')
        if record['stage'].startswith('selection') and not fit <= selection: raise ValueError('Teacher saw selection query')
        detail = record['detail']
        if set(detail['calibration_fit_idx']) != fit or detail['full_data_calibration_used']: raise ValueError('Wrong calibration scope')
        for inner in detail['calibration_trace']:
            a, b = set(inner['fit_idx']), set(inner['eval_idx'])
            if a & b or not a <= fit or not b <= fit or a & evaluation: raise ValueError('Calibration query leakage')
        if detail['outer_fit']['member_count'] != 19: raise ValueError('Incomplete W07 members')
        for member in detail['outer_fit']['members']:
            if set(member['fit_idx']) != fit or member['evaluation_labels_used']: raise ValueError('Member leakage')
    return {'outer_query_excluded': True, 'selection_query_excluded': True,
            'each_training_row_has_row_excluding_teacher_and_calibration': True,
            'full_deployment_weights_used': False, 'stage_count': len(metadata['fit_trace'])}


def run(path):
    started = time.monotonic(); job = runner.read(path); root = Path(job['root'])
    source = Path(job['source_dir'])
    for name, digest in job['source_files'].items():
        if runner.sha(source/name) != digest: raise ValueError('Frozen source changed')
        if name == 'baseline_protocol.py' or name.startswith('parent_engine/'):
            if runner.sha(root/name) != digest: raise ValueError('Isolated dependency changed while building')
    if runner.sha(root/'data/dataset.npz') != job['dataset_hash'] or runner.sha(root/'data/protocol.json') != job['protocol_hash']:
        raise ValueError('Training data changed')
    spec = importlib.util.spec_from_file_location('_steel2_nested_w07_protocol', root/'baseline_protocol.py')
    protocol = importlib.util.module_from_spec(spec); spec.loader.exec_module(protocol)
    def check():
        from worker import check_time
        check_time(root)
    def wrap(owner, attribute):
        original = getattr(owner, attribute)
        if getattr(original, '_steel2_guard', False): return
        @functools.wraps(original)
        def guarded(*args, **kwargs):
            check(); result = original(*args, **kwargs); check(); return result
        guarded._steel2_guard = True; setattr(owner, attribute, guarded)
    cp = protocol.canonical(); original = cp.load_file
    def loader(name, p):
        module = original(name, p)
        if Path(p).resolve() == (protocol.OLD/'canonical_source/runtime.py').resolve() and not getattr(module.load_sources, '_steel2_guard', False):
            original_sources = module.load_sources
            def sources():
                v20, learners, distribution = original_sources()
                wrap(v20.V20Y, 'fit'); wrap(learners, 'fit_predict'); wrap(distribution, '_stage')
                return v20, learners, distribution
            sources._steel2_guard = True
            module.load_sources = sources
        return module
    cp.load_file = loader
    original_module = protocol.module
    def module_loader(name, p):
        module = original_module(name, p)
        if Path(p).resolve() == (protocol.FIVE/'source/distribution.py').resolve():
            wrap(module, '_stage'); wrap(module, 'fit_predict')
        return module
    protocol.module = module_loader
    for function in ('_canonical_fit', '_member_predict', 'calibrated_w07_predict'): wrap(protocol, function)
    contract = protocol.source_contract('w07b')
    folds = job['folds']
    if len(folds) != 1: raise ValueError('One worker per nested fold')
    fold = folds[0]['id']; check()
    confirmation=job.get('kind')=='matched_confirmation_preparation'
    if confirmation:
        # Preparation only: exact T2 and W07 teachers for a frozen finalist.
        t2=protocol.get_parent_bundle(fold,kind='t2',build=True,allow_confirmation=True)
    bundle = protocol.get_parent_bundle(fold, kind='w07b', build=True,allow_confirmation=confirmation)
    if not confirmation:
        with np.load(folds[0]['parent_path'], allow_pickle=False) as parent:
            for name in ('train_idx', 'valid_idx', 'selection_train_idx', 'selection_valid_idx'):
                if not np.array_equal(bundle[name], parent[name]): raise ValueError('Different nested partition')
    arrays = {name: bundle[name] for name in ('train_idx', 'valid_idx', 'selection_train_idx', 'selection_valid_idx',
                                               'selection_train_oof', 'selection_valid_pred', 'train_oof', 'valid_pred')}
    audit = validate_trace(bundle['metadata'], arrays)
    artifact = root/'artifacts'/job['job_id']; artifact.mkdir(parents=True, exist_ok=True)
    prediction = artifact/'nested_predictions.npz'; np.savez_compressed(prediction, **arrays)
    metadata = artifact/'metadata.json'; runner.save(metadata, bundle['metadata'])
    # Exact recipe, dataset and rows match. Any numerical discrepancy is disclosed.
    if confirmation:
        difference=None
        for kind,value in [('parents',t2),('parents_w07',bundle)]:
            destination=root/'data'/kind/fold;destination.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(destination/'predictions.npz',**{k:value[k] for k in arrays})
            meta=dict(value['metadata']);meta['prediction_sha256']=runner.sha(destination/'predictions.npz')
            runner.save(destination/'metadata.json',meta)
    else:
        old_done = runner.read(root/'artifacts'/('W07b_baseline_'+fold)/'DONE.json')
        with np.load(old_done['prediction_path'], allow_pickle=False) as previous:
            if not np.array_equal(previous['valid_idx'], arrays['valid_idx']): raise ValueError('W07 reference rows differ')
            difference = np.abs(previous['valid_pred']-arrays['valid_pred'])
    check()
    if protocol.source_contract('w07b') != contract: raise ValueError('Dependency changed during reconstruction')
    record = {'job_id': job['job_id'], 'status': 'completed', 'kind': 'nested_W07_parent_preparation', 'fold': fold,
              'prediction_path': str(prediction), 'prediction_sha256': runner.sha(prediction),
              'metadata_path': str(metadata), 'metadata_sha256': runner.sha(metadata), 'parent_recipe_hash': bundle['metadata']['parent_recipe_hash'],
              'audit': audit, 'local_only': True, 'official_score_used': False, 'not_a_new_model_performance_result': True,
              'difference_from_same_fold_W07_reference': {'mean_abs': difference.mean(0).tolist(), 'max_abs': difference.max(0).tolist()} if difference is not None else None,
              'historical_confirmation_preparation_only':confirmation,'untouched_holdout_claim':False,
              'wall_seconds': time.monotonic()-started, 'finished_at': runner.now().isoformat()}
    runner.save(artifact/'DONE.json', record)
    print(json.dumps(record, ensure_ascii=False), flush=True)

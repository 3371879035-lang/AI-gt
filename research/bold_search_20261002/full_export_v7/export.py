"""Private, offline full-data export. No candidate is ready merely from cache.

This source is an exporter, not evidence that the full fit or replay has run.
Only prepare/train/infer/verify executed successfully produce READY_SUBMISSION.
"""
from __future__ import annotations
import os
for _var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_var] = '1'
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import pickle
import shutil
import socket
import subprocess
import sys
import time
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parent
RESEARCH = ROOT.parents[1]
BASE = RESEARCH / 'full_export_top5_20261001'
V5 = ROOT.parent / 'structured_residual_v5'
HEAD = ROOT.parent / 'honest_residual_v5' / 'model.py'
PYTHON = Path(r'D:\python\python.exe')
TRAIN_HASH = '937bf381b83e99524138664308d75536d0ff7f62dd5513bb13c5e8f3ff0e42ab'
TEST_HASH = 'b6d89dc36c7cde81fcfaf75b27098210b3c3d10714eea6ec06d5e08191b1533b'
HEAD_HASH = '5c9da86b7b5473b01fa4d6b1060c6ca15e317676967b789ecc8dd59d39f2fd3e'
IDENTITY = 'cc425190b70073a873f648bceb535d305461d6907b25e289e928c16444866501'
MANIFEST_HASH = '4f3a48cce41be003af95df238e5ad219a2cd797fe09df3e4e58fe2635bcf72ce'
HEADER = ['sample_id', 'pred_tap_iron', 'pred_tap_time_len']
FEATURES = ['air_volume', 'cold_air_press', 'hot_air_press', 'oxygen', 'hot_air_temp',
            'coal_rate', 'humidity', 'gas_rate', 'furnace_top_press', 'upper_press_diff',
            'lower_press_diff', 'total_press_diff', 'air_press_ratio', 'furnace_top_temp_avg',
            'air_speed', 'furnace_throat_temp', 'pig', 'all_quality', 'consumption',
            'fuel_rate', 'coke_rate', 'spout_no']
PARENT_ATOL = 1e-8


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def jread(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def jwrite(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def require(value, reason):
    if not value:
        raise ValueError(reason)


def checked(path, expected):
    actual = sha(path)
    require(actual == expected, 'SHA mismatch: ' + str(path))
    return actual


def relative(root, name):
    root = Path(root).resolve()
    path = (root / name).resolve()
    require(path.is_relative_to(root), 'Unsafe relative artifact path')
    return path


def output_dir(path):
    path = Path(path).resolve()
    # A copied frozen exporter runs from the build itself. It may write only
    # that build, whereas the source exporter may create descendant builds.
    copied = (ROOT / 'LOCKS.json').is_file()
    require(path.is_relative_to(ROOT) and (copied or path != ROOT),
            'Builds must stay inside full_export_v7 or their frozen build')
    return path


def read_npz(path, required, optional=()):
    with np.load(path, allow_pickle=False) as archive:
        require(set(archive.files) == set(required) or
                (set(required) <= set(archive.files) <= set(required) | set(optional)),
                'Unexpected NPZ schema; fail closed: ' + str(path))
        return {key: archive[key].copy() for key in archive.files}


def unique_ids(ids, expected=None):
    ids = np.asarray(ids)
    require(ids.ndim == 1 and ids.dtype.kind in 'US', 'IDs must be a string vector')
    require(len(set(ids.tolist())) == len(ids), 'Duplicate IDs')
    if expected is not None:
        require(len(ids) == expected, 'Unexpected row count')
    return ids.astype(str)


def predictions(value, rows):
    value = np.asarray(value)
    require(value.shape == (rows, 2) and np.isfinite(value).all() and np.all(value > 0),
            'Dual predictions must be finite positive n-by-2')
    return value


def assemble_oof(train_ids, parts):
    """Strict coverage and complementary FIT sets, independent of row ordering."""
    train_ids = unique_ids(train_ids)
    lookup = {identifier: i for i, identifier in enumerate(train_ids)}
    counts = np.zeros(len(train_ids), dtype=int)
    out = np.empty((len(train_ids), 2), dtype=np.float64)
    all_ids = set(train_ids.tolist())
    for part in parts:
        query_ids, fit_ids = unique_ids(part['query_ids']), unique_ids(part['fit_ids'])
        query_set, fit_set = set(query_ids.tolist()), set(fit_ids.tolist())
        require(query_set.isdisjoint(fit_set) and query_set | fit_set == all_ids,
                'OOF query must be excluded from its complete complementary teacher FIT')
        pred = predictions(part['prediction'], len(query_ids))
        index = np.array([lookup[identifier] for identifier in query_ids])
        counts[index] += 1
        out[index] = pred
    require(np.all(counts == 1), 'Each official training row must receive exactly one OOF prediction')
    return out


def audit_inputs():
    """Read metadata/FIT truth; never open official test labels or score answers."""
    session = jread(BASE / 'SESSION.json')
    train_path, test_path = BASE / 'data/official_train.npz', BASE / 'data/official_test_features.npz'
    checked(train_path, TRAIN_HASH)
    checked(test_path, TEST_HASH)
    require(session['train_sha256'] == TRAIN_HASH and session['test_feature_sha256'] == TEST_HASH,
            'Official source export session mismatch')
    train = read_npz(train_path, ('X', 'y', 'ids', 'names'))
    test = read_npz(test_path, ('X', 'ids', 'names'))
    tid, qid = unique_ids(train['ids'], 2754), unique_ids(test['ids'], 322)
    require(set(tid.tolist()).isdisjoint(qid.tolist()), 'Official train/test IDs overlap')
    require(train['X'].shape == (2754, 22) and test['X'].shape == (322, 22), 'Official feature shape mismatch')
    require(np.isfinite(train['X']).all() and np.isfinite(test['X']).all(), 'Nonfinite official features')
    predictions(train['y'], 2754)
    require(train['names'].tolist() == FEATURES and test['names'].tolist() == FEATURES, 'Canonical feature order mismatch')
    lookup = {identifier: i for i, identifier in enumerate(tid)}
    jobs = {job['id']: job for job in session['teacher_jobs']}
    parts, receipts = [], []
    for name in ['fit_oof0', 'fit_oof1', 'fit_oof2', 'full_test']:
        job = jobs[name]
        data_path = BASE / 'data' / (name + '.npz')
        pred_path = BASE / 'teachers' / name / 'prediction.npz'
        result_path = BASE / 'teachers' / name / 'RESULT.json'
        result = jread(result_path)
        checked(data_path, job['data_sha256'])
        checked(pred_path, result['prediction_sha256'])
        require(result['status'] == 'completed' and result['data_sha256'] == job['data_sha256'], 'Invalid teacher receipt')
        meta = result['metadata']
        require(meta['fit_labels_only'] is True and meta['query_target_fields'] is False and
                result['network_blocked'] is True and result['exact_model_replay'] is True,
                'Teacher legal replay receipt incomplete')
        data = read_npz(data_path, ('fit_x', 'fit_y', 'fit_ids', 'query_x', 'query_ids', 'names'))
        part = read_npz(pred_path, ('prediction', 'query_ids', 'fit_ids'), ('functions', 'sensitivity'))
        require(np.array_equal(data['fit_ids'], part['fit_ids']) and
                np.array_equal(data['query_ids'], part['query_ids']), 'Teacher prediction/data ID mismatch')
        fi = np.array([lookup[str(identifier)] for identifier in data['fit_ids']])
        require(np.array_equal(data['fit_x'], train['X'][fi]) and
                np.array_equal(data['fit_y'], train['y'][fi]), 'Teacher FIT data differs from official source')
        require(data['names'].tolist() == FEATURES, 'Teacher feature order mismatch')
        if name == 'full_test':
            require(np.array_equal(data['fit_ids'], tid) and np.array_equal(data['query_ids'], qid),
                    'Full teacher FIT/query IDs mismatch')
            require(np.array_equal(data['query_x'], test['X']), 'Full teacher query features mismatch')
            parent = predictions(part['prediction'], 322)
            require(meta['identity'] == IDENTITY and meta['models_manifest_sha256'] == MANIFEST_HASH,
                    'Frozen full T2 model identity mismatch')
        else:
            qi = np.array([lookup[str(identifier)] for identifier in data['query_ids']])
            require(np.array_equal(data['query_x'], train['X'][qi]), 'OOF query features differ from official source')
            require(len(fi) == 1836 and len(qi) == 918, 'OOF teacher sizes mismatch')
            parts.append(part)
        receipts.append(dict(id=name, data_sha256=sha(data_path), prediction_sha256=sha(pred_path),
                             receipt_sha256=sha(result_path), fit_rows=len(data['fit_ids']),
                             query_rows=len(data['query_ids']), no_query_targets=True))
    oof = assemble_oof(tid, parts)
    runtime_root = BASE / 'source/t2/canonical_source'
    models = BASE / 'teachers/full_test/restricted_bank/canonical_fits/cc425190b70073a873f648bc/models'
    manifest = jread(models / 'ARTIFACT_MANIFEST.json')
    checked(models / 'ARTIFACT_MANIFEST.json', MANIFEST_HASH)
    for filename, digest in manifest['models'].items():
        checked(relative(models, filename), digest)
    for filename, digest in manifest['sources'].items():
        checked(relative(runtime_root, filename), digest)
    checked(HEAD, HEAD_HASH)
    v5_session = jread(V5 / 'SESSION.json')
    require(v5_session['sources']['honest_model.py'] == HEAD_HASH, 'V5 source freeze mismatch')
    provenance = dict(schema='full_export_input_audit_v1', train_sha256=TRAIN_HASH, test_feature_sha256=TEST_HASH,
        session_sha256=sha(BASE / 'SESSION.json'), official_source_hashes=session['official_source_hashes'],
        train_rows=2754, test_rows=322, fields=FEATURES, test_targets_physically_absent=True,
        oof_rows_exactly_once=True, oof_teacher_fit_excludes_query=True, teacher_receipts=receipts,
        runtime_sha256=sha(runtime_root / 'runtime.py'), model_manifest_sha256=MANIFEST_HASH,
        model_identity=IDENTITY, frozen_head_source_sha256=HEAD_HASH,
        v5_session_sha256=sha(V5 / 'SESSION.json'), own_inner_freeze_sha256=sha(V5 / 'OUTER_FREEZE.json'),
        v5_outer_review_sha256=sha(V5 / 'OUTER_REVIEW.json'), v5_feedback_review_sha256=sha(V5 / 'FEEDBACK_REVIEW.json'),
        raw_train_labels_local_only=True, actual_fresh_canonical_inference_run=False,
        official_score_used_for_training_selection=False, compared_to_C063=False,
        interpretation='Complete candidates on actual T2; preserved risk lines, not proven improvements over C063.')
    return train, test, oof, parent, runtime_root, models, provenance


def frozen_recipe(candidate):
    expected = {'magnitude_time4': ('dev1', 'inner_H_time_dev1', 'time', 4),
                'magnitude_dual12': ('dev0', 'inner_H_dual_dev0', 'both', 12)}
    require(candidate in expected, 'Unknown frozen forest candidate')
    fold, job, scope, steps = expected[candidate]
    freeze = jread(V5 / 'OUTER_FREEZE.json')
    require(freeze['graph_and_epoch_frozen_before_outer'] is True and freeze['outer_worker_labels_absent'] is True,
            'Own-inner graph/steps were not frozen before outer')
    matches = [row for row in freeze['selected'] if row['source_job'] == job and row['role'] == 'winner']
    require(len(matches) == 1, 'Ambiguous own-inner frozen recipe')
    record = matches[0]
    require(record['fold'] == fold and record['steps'] == steps and record['config']['target_scope'] == scope and
            record['config']['method'] == 'honest_forest', 'Unexpected own-inner recipe')
    result_path = V5 / 'results' / job / 'RESULT.json'
    if not result_path.exists():
        result_path = V5 / 'jobs' / job / 'RESULT.json'
    require(result_path.is_file(), 'Own-inner RESULT missing')
    inner = jread(result_path)
    require(inner['steps'] == steps, 'Inner checkpoint differs from freeze')
    return dict(schema='locked_full_recipe_v1', candidate=candidate, config=record['config'],
                fixed_steps=steps, seed=jread(V5 / 'SESSION.json')['seed'], input_mode='official_plus_t2',
                model_entry='candidate_model.py', model_sha256=HEAD_HASH, source_job=job, own_inner_fold=fold,
                own_inner_result_sha256=sha(result_path), own_inner_freeze_sha256=sha(V5 / 'OUTER_FREEZE.json'),
                recipe_selected_before_outer=True, outer_or_test_tuning=False, deployment_mix=None,
                original_query_labels_absent=True, candidate_status='PRESERVED_RISK_LINE_NOT_PROVEN_OVER_C063')


def plugin_recipe(path):
    """A future source plugin must arrive already frozen from own-inner feedback.

    This validates the artifact contract; it does not manufacture scientific
    evidence. The caller audits the own-inner provenance and source independence.
    """
    recipe = jread(path)
    for key in ('candidate', 'config', 'fixed_steps', 'seed', 'input_mode', 'source_file', 'source_sha256',
                'own_inner_result_file', 'own_inner_result_sha256', 'recipe_selected_before_outer', 'outer_or_test_tuning'):
        require(key in recipe, 'Plugin recipe missing ' + key)
    require(recipe['recipe_selected_before_outer'] is True and recipe['outer_or_test_tuning'] is False,
            'Plugin must be independently locked before query/outer evaluation')
    require(recipe['input_mode'] in ('official_only', 'official_plus_t2') and
            isinstance(recipe['fixed_steps'], int) and recipe['fixed_steps'] >= 0, 'Invalid plugin contract')
    recipe.setdefault('input_columns', 24 if recipe['input_mode'] == 'official_plus_t2' else 22)
    require(recipe['input_columns'] in (22, 24) and
            (recipe['input_mode'] != 'official_plus_t2' or recipe['input_columns'] == 24),
            'Input columns must be 22 or 24; T2 residual heads require 24')
    for name in ('source_file', 'own_inner_result_file'):
        require(Path(recipe[name]).resolve().is_relative_to(Path(r'D:\AI+钢铁').resolve()),
                'Plugin sources and feedback must stay in this authorized workspace')
        require('钢铁1' not in str(Path(recipe[name]).resolve()) and
                '钢铁2' not in str(Path(recipe[name]).resolve()), 'Protected source directory')
    checked(recipe['source_file'], recipe['source_sha256'])
    checked(recipe['own_inner_result_file'], recipe['own_inner_result_sha256'])
    inner = jread(recipe['own_inner_result_file'])
    require(inner.get('stage') == 'inner' and inner.get('steps') == recipe['fixed_steps'] and
            inner.get('official_score_used', False) is False, 'Plugin steps must come from actual own-inner RESULT')
    require(inner.get('config') == recipe['config'], 'Plugin graph differs from the frozen own-inner configuration')
    require(recipe['source_sha256'] in inner.get('sources', {}).values(),
            'Plugin source was not part of the actual own-inner source freeze')
    structural = lambda cfg: {key: value for key, value in cfg.items() if key not in ('id', 'line')}
    require(structural(inner.get('config', {})) == structural(recipe['config']),
            'Plugin graph/config differs from the measured frozen own-inner recipe')
    require(recipe['source_sha256'] in inner.get('sources', {}).values(),
            'Plugin source SHA not present in measured own-inner RESULT')
    recipe.update(schema='locked_full_plugin_recipe_v1', model_entry='candidate_model.py',
                  model_sha256=recipe['source_sha256'], deployment_mix=None,
                  candidate_status='PRESERVED_RISK_LINE_NOT_PROVEN_OVER_C063')
    return recipe


def tree_hashes(path):
    return {p.relative_to(path).as_posix(): sha(p) for p in sorted(Path(path).rglob('*'))
            if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'}


def check_build(build):
    build = output_dir(build)
    if (build / 'BUILD_STATUS.json').exists():
        require(sha(build / 'LOCKS.json') == jread(build / 'BUILD_STATUS.json')['locks_sha256'],
                'Frozen lock file was changed after prepare')
    locks = jread(build / 'LOCKS.json')
    for name, digest in locks.items():
        checked(relative(build, name), digest)
    return build, jread(build / 'recipe.json')


def prepare(build, candidate=None, recipe_path=None):
    build = output_dir(build)
    require(not build.exists(), 'Refusing to overwrite a prepared/trained build')
    train, test, oof, parent, runtime, models, provenance = audit_inputs()
    recipe = plugin_recipe(recipe_path) if recipe_path else frozen_recipe(candidate)
    build.mkdir(parents=True)
    shutil.copy2(__file__, build / 'export.py')
    for filename in ('REPRODUCTION.md',):
        if (ROOT / filename).exists():
            shutil.copy2(ROOT / filename, build / filename)
    (build / 'head_source').mkdir()
    shutil.copy2(Path(recipe.get('source_file', HEAD)), build / 'head_source/candidate_model.py')
    shutil.copytree(runtime, build / 'parent_runtime', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copytree(models, build / 'parent_models')
    np.savez_compressed(build / 'fit.npz', X=train['X'], y=train['y'], ids=train['ids'], names=train['names'], oof_parent=oof)
    np.savez_compressed(build / 'test_features.npz', X=test['X'], ids=test['ids'], names=test['names'])
    np.savez_compressed(build / 'parent_reference.npz', prediction=parent, query_ids=test['ids'])
    recipe.update(exporter_sha256=sha(build / 'export.py'))
    jwrite(build / 'recipe.json', recipe)
    jwrite(build / 'PROVENANCE.json', provenance)
    protected = ['export.py', 'recipe.json', 'PROVENANCE.json', 'fit.npz', 'test_features.npz', 'parent_reference.npz']
    locks = {name: sha(build / name) for name in protected}
    for directory in ('head_source', 'parent_runtime', 'parent_models'):
        locks.update({directory + '/' + name: digest for name, digest in tree_hashes(build / directory).items()})
    jwrite(build / 'LOCKS.json', locks)
    jwrite(build / 'BUILD_STATUS.json', dict(state='PREPARED_NOT_TRAINED', candidate=recipe['candidate'],
        full_fit_performed=False, fresh_canonical_inference_performed=False, ready_submission=False,
        locks_sha256=sha(build / 'LOCKS.json'), local_private_artifacts=True))
    return {'build': str(build), 'state': 'PREPARED_NOT_TRAINED', 'candidate': recipe['candidate']}


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def head_x(x, parent, mode, input_columns=None):
    if mode == 'official_plus_t2':
        require(input_columns in (None, 24), 'T2 head input requires 24 columns')
        return np.column_stack([x, parent])
    require(mode == 'official_only' and input_columns in (None, 22, 24), 'Invalid official-only input contract')
    # Some independently trained direct model APIs reserve 24 physical slots
    # but consume only the first 22. Never give those models real T2 values.
    return np.column_stack([x, np.full((len(x), 2), np.nan)]) if input_columns == 24 else x


def offline():
    def blocked(*args, **kwargs):
        raise RuntimeError('Offline reproduction prohibits network access')
    socket.socket.connect = blocked
    socket.socket.connect_ex = blocked
    socket.create_connection = blocked
    socket.getaddrinfo = blocked


def audit_parent():
    """Standalone actual parent replay; no new head fit and no predictions export."""
    offline()
    path = BASE / 'data/official_test_features.npz'
    checked(path, TEST_HASH)
    test = read_npz(path, ('X', 'ids', 'names'))
    require(test['X'].shape == (322, 22) and test['names'].tolist() == FEATURES,
            'Parent replay query schema must be the official label-free 322 rows')
    runtime_root = BASE / 'source/t2/canonical_source'
    models = BASE / 'teachers/full_test/restricted_bank/canonical_fits/cc425190b70073a873f648bc/models'
    checked(models / 'ARTIFACT_MANIFEST.json', MANIFEST_HASH)
    runtime = load_module(runtime_root / 'runtime.py', 'canonical_runtime')
    runtime.verify_models(models)
    import pandas as pd
    frame = pd.DataFrame(test['X'], columns=FEATURES)
    frame['sample_id'] = test['ids']
    begin = time.time()
    parent = predictions(runtime.predict_frame(frame, models=models), 322)
    reference_path = BASE / 'teachers/full_test/prediction.npz'
    checked(reference_path, jread(BASE / 'teachers/full_test/RESULT.json')['prediction_sha256'])
    reference = read_npz(reference_path, ('prediction', 'query_ids', 'fit_ids'), ('functions', 'sensitivity'))
    require(np.array_equal(reference['query_ids'], test['ids']), 'Parent replay reference IDs mismatch')
    error = float(np.max(np.abs(parent - reference['prediction'])))
    require(np.allclose(parent, reference['prediction'], rtol=0, atol=PARENT_ATOL), 'Actual parent replay drift: ' + str(error))
    result = dict(state='ACTUAL_PARENT_RUNTIME_REPLAY_PASSED', query_rows=322,
        max_absolute_drift=error, atol=PARENT_ATOL, rtol=0, process_id=os.getpid(),
        executable=sys.executable, runtime_sha256=sha(runtime_root / 'runtime.py'),
        manifest_sha256=MANIFEST_HASH, elapsed_seconds=time.time() - begin,
        query_labels_physically_absent=True, network_blocked=True,
        new_head_fit_performed=False, ready_submission=False, predictions_exported=False)
    jwrite(ROOT / 'PARENT_RUNTIME_CHECK.json', result)
    return result


def train(build):
    offline()
    build, recipe = check_build(build)
    status = jread(build / 'BUILD_STATUS.json')
    require(status['state'] == 'PREPARED_NOT_TRAINED', 'Training is single-shot; refuses repeat or overwritten model')
    fit = read_npz(build / 'fit.npz', ('X', 'y', 'ids', 'names', 'oof_parent'))
    require(fit['X'].shape == (2754, 22), 'Full FIT rows mismatch')
    module = load_module(build / 'head_source/candidate_model.py', 'candidate_model')
    x = head_x(fit['X'], fit['oof_parent'], recipe['input_mode'], recipe.get('input_columns'))
    model = module.create(recipe['config'])
    begun = time.time()
    receipt = model.fit(x, fit['y'], fixed=recipe['fixed_steps'], selection=None, seed=recipe['seed'])
    require(receipt['steps'] == recipe['fixed_steps'], 'Fixed own-inner steps were not honored')
    nan_parent_slots = recipe['input_mode'] == 'official_only' and recipe.get('input_columns') == 24
    if nan_parent_slots:
        require(receipt.get('direct_origin_reads_baseline_slots') is False,
                'Official-only 24-column plugin must attest that the reserved parent slots are not read')
    fitted = predictions(model.predict(x), 2754)
    # A zero residual control must reproduce supplied actual T2 exactly. This
    # compares model behavior, not an official score or a retrained parent.
    zero_exact = None
    if recipe['input_mode'] == 'official_plus_t2':
        zero = module.create(recipe['config'])
        zero.fit(x, fit['y'], fixed=0, selection={'malformed': True}, seed=recipe['seed'])
        zero_exact = np.array_equal(zero.predict(x), fit['oof_parent'])
        require(zero_exact, 'Zero new head changed parent predictions')
    with (build / 'head.pkl').open('wb') as stream:
        pickle.dump(model, stream, protocol=pickle.HIGHEST_PROTOCOL)
    with (build / 'head.pkl').open('rb') as stream:
        loaded = pickle.load(stream)
    require(np.array_equal(loaded.predict(x), fitted), 'Head save/load not exact')
    jwrite(build / 'TRAINING_RECEIPT.json', dict(state='FULL_FIT_COMPLETED', fit_rows=2754,
        model_sha256=sha(build / 'head.pkl'), recipe_sha256=sha(build / 'recipe.json'),
        locks_sha256=sha(build / 'LOCKS.json'), source_sha256=recipe['model_sha256'],
        fixed_steps=recipe['fixed_steps'], actual_steps=receipt['steps'], selection_supplied=False,
        input_mode=recipe['input_mode'], input_columns=x.shape[1],
        actual_parent_predictions_supplied_to_head=recipe['input_mode'] == 'official_plus_t2',
        parent_slots_filled_nan=nan_parent_slots,
        parent_slots_not_read=nan_parent_slots or None,
        new_fit_scope='new head full-FIT cold training; frozen historical T2 parent not retrained here',
        elapsed_seconds=time.time() - begun, zero_head_exact_parent=zero_exact,
        save_load_exact=True, training_result=receipt, model_private_no_public_release=True))
    status.update(state='TRAINED_NOT_VERIFIED', full_fit_performed=True,
                  training_receipt_sha256=sha(build / 'TRAINING_RECEIPT.json'))
    jwrite(build / 'BUILD_STATUS.json', status)
    return {'build': str(build), 'state': status['state'], 'steps': receipt['steps']}


def write_submission(folder, ids, prediction):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    ids = unique_ids(ids)
    prediction = predictions(prediction, len(ids))
    path = folder / 'result.csv'
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(HEADER)
        for identifier, row in zip(ids, prediction):
            writer.writerow([identifier, f'{row[0]:.10f}', f'{row[1]:.10f}'])
    zipped = folder / '求放过_bf_tap_predict_round2.zip'
    with zipfile.ZipFile(zipped, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        # Stable ZIP metadata makes a second fresh inference byte-identical.
        info = zipfile.ZipInfo('result.csv', date_time=(2026, 10, 2, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        archive.writestr(info, path.read_bytes())
    return path, zipped


def infer(build, destination='submission', record=True):
    offline()
    build, recipe = check_build(build)
    training = jread(build / 'TRAINING_RECEIPT.json')
    require(training['state'] == 'FULL_FIT_COMPLETED' and training['fit_rows'] == 2754,
            'Cannot infer a head without a completed full fit')
    checked(build / 'head.pkl', training['model_sha256'])
    require(training['recipe_sha256'] == sha(build / 'recipe.json') and
            training['locks_sha256'] == sha(build / 'LOCKS.json'), 'Training artifact freeze mismatch')
    test = read_npz(build / 'test_features.npz', ('X', 'ids', 'names'))
    require(test['X'].shape == (322, 22) and test['names'].tolist() == FEATURES, 'Label-blind test schema mismatch')
    # This executes actual frozen model inference. parent_reference is used
    # only afterwards to verify provenance, never to feed the residual head.
    runtime = load_module(build / 'parent_runtime/runtime.py', 'canonical_runtime')
    runtime.verify_models(build / 'parent_models')
    import pandas as pd
    frame = pd.DataFrame(test['X'], columns=FEATURES)
    frame['sample_id'] = test['ids']
    parent = predictions(runtime.predict_frame(frame, models=build / 'parent_models'), 322)
    reference = read_npz(build / 'parent_reference.npz', ('prediction', 'query_ids'))
    require(np.array_equal(reference['query_ids'], test['ids']), 'Parent reference IDs mismatch')
    error = float(np.max(np.abs(parent - reference['prediction'])))
    require(np.allclose(parent, reference['prediction'], atol=PARENT_ATOL, rtol=0),
            'Fresh frozen T2 inference differs from cached legal teacher: ' + str(error))
    load_module(build / 'head_source/candidate_model.py', 'candidate_model')
    with (build / 'head.pkl').open('rb') as stream:
        model = pickle.load(stream)
    x = head_x(test['X'], parent, recipe['input_mode'], recipe.get('input_columns'))
    prediction = predictions(model.predict(x), 322)
    require(np.array_equal(model.predict(x), prediction), 'Head inference repeated result changed')
    folder = relative(build, destination)
    path, zipped = write_submission(folder, test['ids'], prediction)
    receipt = dict(state='FRESH_INFERENCE_COMPLETED', process_id=os.getpid(), executable=sys.executable,
        rows=322, columns=HEADER, test_targets_physically_absent=True, offline_network_blocked=True,
        actual_frozen_parent_model_executed=True, cached_parent_only_used_after_actual_inference=True,
        fresh_parent_max_absolute_drift=error, parent_atol=PARENT_ATOL, parent_rtol=0,
        parent_manifest_sha256=sha(build / 'parent_models/ARTIFACT_MANIFEST.json'),
        training_receipt_sha256=sha(build / 'TRAINING_RECEIPT.json'), model_sha256=sha(build / 'head.pkl'),
        result_sha256=sha(path), zip_sha256=sha(zipped), output_dir=str(folder),
        input_mode=recipe['input_mode'], input_columns=x.shape[1],
        actual_parent_predictions_supplied_to_head=recipe['input_mode'] == 'official_plus_t2',
        parent_slots_filled_nan=recipe['input_mode'] == 'official_only' and recipe.get('input_columns') == 24,
        parent_slots_not_read=training.get('parent_slots_not_read'),
        candidate=recipe['candidate'], official_score=None, proven_better_than_C063=False)
    jwrite(folder / 'INFERENCE_RECEIPT.json', receipt)
    if record:
        status = jread(build / 'BUILD_STATUS.json')
        status.update(state='INFERRED_AWAITING_VERIFY', fresh_canonical_inference_performed=True,
                      ready_submission=False, submission_inference_receipt_sha256=sha(folder / 'INFERENCE_RECEIPT.json'))
        jwrite(build / 'BUILD_STATUS.json', status)
    return receipt


def validate_submission(folder, ids):
    folder = Path(folder)
    ids = unique_ids(ids)
    with (folder / 'result.csv').open(encoding='utf-8', newline='') as stream:
        reader = csv.reader(stream)
        require(next(reader) == HEADER, 'Submission columns invalid')
        rows = list(reader)
    require(len(rows) == len(ids) and all(len(row) == 3 for row in rows), 'Submission shape invalid')
    require([row[0] for row in rows] == ids.tolist(), 'Submission ID order differs')
    predictions(np.asarray([row[1:] for row in rows], dtype=float), len(ids))
    with zipfile.ZipFile(folder / '求放过_bf_tap_predict_round2.zip') as archive:
        require(archive.namelist() == ['result.csv'] and archive.read('result.csv') == (folder / 'result.csv').read_bytes(),
                'ZIP must contain only the identical result.csv')


def verify(build):
    build, recipe = check_build(build)
    first = jread(build / 'submission/INFERENCE_RECEIPT.json')
    require(first['actual_frozen_parent_model_executed'] is True, 'First export was not actual parent inference')
    require(Path(sys.executable).resolve() == PYTHON.resolve(), 'Use the authorized D:\\python\\python.exe')
    # The second inference is a genuinely fresh interpreter, not an in-memory
    # repeat of a cached parent prediction or a loaded fitted Python object.
    completed = subprocess.run([str(PYTHON), '-X', 'utf8', '-B', str(build / 'export.py'),
                               'infer', '--build', str(build), '--destination', 'fresh_verification', '--no-record'],
                              capture_output=True, text=True, encoding='utf-8', timeout=1800)
    require(completed.returncode == 0, 'Fresh process reproduction failed: ' + completed.stderr[-6000:])
    second = jread(build / 'fresh_verification/INFERENCE_RECEIPT.json')
    require(second['process_id'] != first['process_id'] and second['process_id'] != os.getpid(),
            'Fresh reproduction process identity check failed')
    require(first['result_sha256'] == second['result_sha256'] and first['zip_sha256'] == second['zip_sha256'],
            'Fresh-process CSV/ZIP are not byte-identical')
    test = read_npz(build / 'test_features.npz', ('X', 'ids', 'names'))
    for folder in ('submission', 'fresh_verification'):
        validate_submission(build / folder, test['ids'])
        receipt = first if folder == 'submission' else second
        checked(build / folder / 'result.csv', receipt['result_sha256'])
        checked(build / folder / '求放过_bf_tap_predict_round2.zip', receipt['zip_sha256'])
    result = dict(state='READY_SUBMISSION', candidate=recipe['candidate'], fit_rows=2754, test_rows=322,
        full_fixed_fit_complete=True, two_fresh_parent_inferences=True, fresh_process_csv_exact=True,
        new_fit_scope='new head only; frozen historical T2 parent source and existing audited full fits',
        fresh_process_zip_exact=True, official_score=None, proven_better_than_C063=False,
        classification='complete actual-T2 candidate / preserved risk line, not established best',
        source_job=recipe.get('source_job'), fixed_steps=recipe['fixed_steps'],
        result_sha256=first['result_sha256'], zip_sha256=first['zip_sha256'],
        zip_path=str(build / 'submission/求放过_bf_tap_predict_round2.zip'),
        receipt_sha256=sha(build / 'TRAINING_RECEIPT.json'), lock_sha256=sha(build / 'LOCKS.json'),
        data_model_predictions_private_do_not_publish=True)
    jwrite(build / 'READY_SUBMISSION.json', result)
    status = jread(build / 'BUILD_STATUS.json')
    status.update(state='READY_SUBMISSION', ready_submission=True,
                  ready_receipt_sha256=sha(build / 'READY_SUBMISSION.json'))
    jwrite(build / 'BUILD_STATUS.json', status)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['audit', 'audit-parent', 'prepare', 'train', 'infer', 'verify'])
    parser.add_argument('--build')
    parser.add_argument('--candidate', choices=['magnitude_time4', 'magnitude_dual12'])
    parser.add_argument('--plugin-recipe')
    parser.add_argument('--destination', default='submission')
    parser.add_argument('--no-record', action='store_true')
    args = parser.parse_args()
    try:
        if args.command == 'audit-parent':
            result = audit_parent()
        elif args.command == 'audit':
            result = audit_inputs()[-1]
            result['frozen_recipes'] = [frozen_recipe(key) for key in ('magnitude_time4', 'magnitude_dual12')]
            jwrite(ROOT / 'INPUT_AUDIT.json', result)
        else:
            require(args.build, '--build required')
            if args.command == 'prepare':
                require(bool(args.candidate) != bool(args.plugin_recipe), 'Choose exactly candidate or plugin recipe')
                result = prepare(args.build, args.candidate, args.plugin_recipe)
            elif args.command == 'train':
                result = train(args.build)
            elif args.command == 'infer':
                result = infer(args.build, args.destination, not args.no_record)
            else:
                result = verify(args.build)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    except Exception as error:
        if args.build:
            try:
                build = output_dir(args.build)
                jwrite(build / 'FAILED_CLOSED.json', dict(command=args.command, error=repr(error), ready_submission=False))
                if (build / 'BUILD_STATUS.json').exists():
                    status = jread(build / 'BUILD_STATUS.json')
                    status.update(previous_state=status['state'], state='FAILED_CLOSED', ready_submission=False)
                    jwrite(build / 'BUILD_STATUS.json', status)
            except Exception:
                pass
        raise


if __name__ == '__main__':
    main()

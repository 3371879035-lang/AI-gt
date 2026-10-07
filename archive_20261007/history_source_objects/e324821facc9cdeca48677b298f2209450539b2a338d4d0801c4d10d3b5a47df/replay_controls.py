"""Portable, model-only replay of exact repeat-inner T2 and calibrated W07.

Preparation filters official CSV rows before parsing target values. Replay never
opens a target file. Reference arrays are auditor inputs, never predictor inputs.
No fitting, optimizer step, CUDA allocation, outer readout or C063 training.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time

for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
NUMERIC = ['air_volume', 'cold_air_press', 'hot_air_press', 'oxygen', 'hot_air_temp',
           'coal_rate', 'humidity', 'gas_rate', 'furnace_top_press', 'upper_press_diff',
           'lower_press_diff', 'total_press_diff', 'air_press_ratio', 'furnace_top_temp_avg',
           'air_speed', 'furnace_throat_temp', 'pig', 'all_quality', 'consumption',
           'fuel_rate', 'coke_rate']
FEATURES = NUMERIC + ['spout_no']
TARGETS = ['tap_iron', 'tap_time_len']
SEEDS = [260927, 260928, 260931, 260932, 260933, 260934]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda: file.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True,
                                    separators=(',', ':')).encode()).hexdigest()


def idsha(ids):
    return hashlib.sha256('\n'.join(ids).encode()).hexdigest()


def copy_exact(source, destination, expected=None):
    source, destination = Path(source), Path(destination)
    actual = sha(source)
    if expected is not None and actual != expected:
        raise ValueError('Source hash differs: ' + str(source))
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if sha(destination) != actual:
            raise ValueError('Never overwrite a differing capsule artifact')
    else:
        shutil.copyfile(source, destination)
    if sha(destination) != actual:
        raise ValueError('Copy changed bytes')
    return actual


def module(name, path):
    path = Path(path).resolve()
    if name in sys.modules:
        if Path(sys.modules[name].__file__).resolve() != path:
            raise RuntimeError('Conflicting source origin')
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return obj


def official_input(official, allowed_ids, fit_ids):
    """Only FIT target substrings are converted into numerical truth."""
    import numpy as np
    official = Path(official)
    fit_set, allowed = set(fit_ids), set(allowed_ids)
    spout, truths, canonical_ids = {}, {}, []
    samples = official / 'train_samples.csv'
    with samples.open(encoding='utf-8-sig', newline='') as file:
        if file.readline().rstrip('\r\n') != 'sample_id,spout_no,tap_iron,tap_time_len':
            raise ValueError('Official samples schema differs')
        for line in file:
            sid, nominal, rest = line.rstrip('\r\n').split(',', 2)
            canonical_ids.append(sid)
            if sid in allowed:
                spout[sid] = int(nominal)
            if sid in fit_set:
                iron, duration = rest.split(',')
                truths[sid] = [float(iron), float(duration)]
            # No numerical parsing or retention of non-FIT target substrings.
    if len(canonical_ids) != 2754 or len(set(canonical_ids)) != 2754:
        raise ValueError('Official canonical IDs differ')
    numeric = {}
    with (official / 'train_features.csv').open(encoding='utf-8-sig', newline='') as file:
        reader = csv.reader(file)
        if next(reader) != ['sample_id'] + NUMERIC:
            raise ValueError('Official feature order differs')
        for row in reader:
            if row[0] in allowed:
                numeric[row[0]] = [float(v) for v in row[1:]]
    if set(numeric) != allowed or set(spout) != allowed or set(truths) != fit_set:
        raise ValueError('Requested official input membership incomplete')
    x = np.array([numeric[s] + [spout[s]] for s in allowed_ids], dtype=np.float64)
    y = np.array([truths[s] for s in fit_ids], dtype=np.float64)
    if not np.isfinite(x).all() or not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError('Nonfinite official FIT data')
    return x, y, canonical_ids


def prepare(args):
    import numpy as np
    archive = Path(args.archive).resolve()
    capsule = Path(args.capsule).resolve()
    official = Path(args.official).resolve()
    if capsule.exists():
        raise FileExistsError('Capsule already exists; preserve it and replay instead')
    if not str(capsule).startswith(str(HERE.resolve()) + os.sep):
        raise ValueError('Preparation writes only under the owned directory')
    frozen = read(archive / 'frozen_repeat_20261001/reports/freeze.json')
    episode = read(archive / 'table_episode_learner_20261002/reports/PREFIT_FREEZE.json')
    requested = {s['name']: s for s in episode['scopes']
                 if s['name'].startswith('repeat_f') and s['name'].endswith('_inner')}
    expected = frozen['official_train_hashes']
    if not isinstance(expected, dict):
        raise ValueError('Unexpected official hash contract')
    checked = {}
    for name in ['train_samples.csv', 'train_features.csv']:
        entry = expected[name]
        digest = entry if isinstance(entry, str) else entry['sha256']
        if sha(official / name) != digest:
            raise ValueError('Fresh official CSV differs from archived data: ' + name)
        checked[name] = digest
    capsule.mkdir(parents=True)
    canonical_origin = archive / 'frozen_repeat_20261001/cold/workspace_f0/parent_engine/canonical/canonical_source'
    canonical = capsule / 'source/canonical'
    source_manifest = read(canonical_origin / 'SOURCE_MANIFEST.json')
    for name, digest in source_manifest.items():
        copy_exact(canonical_origin / name, canonical / name, digest)
    copy_exact(canonical_origin / 'SOURCE_MANIFEST.json', canonical / 'SOURCE_MANIFEST.json')
    w07_origin = archive / 'frozen_repeat_20261001/cold/workspace_f0/parent_engine/w07/source/distribution.py'
    copy_exact(w07_origin, capsule / 'source/w07/distribution.py')
    c063_origin = archive / 'c063_source_inputs/extracted/c063_cold_source_20261002'
    copy_exact(c063_origin / 'src/snapshots/24ba3f6e713d67f4a44d/warm_channel_coupling.py',
               capsule / 'source/c063/warm_channel_coupling.py')
    copy_exact(c063_origin / 'C063_RECIPE.json', capsule / 'source/c063/C063_RECIPE.json')
    provenance = {'official_csv_sha256': checked, 'archive_freeze_sha256': sha(archive / 'frozen_repeat_20261001/reports/freeze.json'),
                  'scope_claim': 'exact historically reused repeat-inner only; no untouched/official score claim',
                  'C063_inner_head_available': False, 'C063_training_started': False,
                  'query_truth_numeric_parsing': False, 'outer_prediction_arrays_opened': False,
                  'new_model_training': False, 'GPU_used': False, 'folds': []}
    for fold in range(3):
        scope = requested[f'repeat_f{fold}_inner']
        fit_ids, query_ids = scope['fit_ids'], scope['query_ids']
        if len(fit_ids) != 1468 or len(query_ids) != 368 or set(fit_ids) & set(query_ids):
            raise ValueError('Invalid requested scope')
        saved_ids = frozen['split_ids'][str(fold)]
        if fit_ids != saved_ids['inner_fit'] or query_ids != saved_ids['inner_query']:
            raise ValueError('Episode/frozen repeat IDs differ')
        workspace = archive / f'frozen_repeat_20261001/cold/workspace_f{fold}'
        envelope = next((workspace / 'cache/parents/W07b_19_unique_members_fold_internal_calibration_v1').glob('**/metadata.json'))
        parent_metadata = read(envelope)
        trace = next(t for t in parent_metadata['fit_trace'] if t['stage'] == 'selection_valid')
        allowed_ids = fit_ids + query_ids
        x, y, canonical_ids = official_input(official, allowed_ids, fit_ids)
        fit_idx, query_idx = trace['fit_idx'], trace['eval_idx']
        if [canonical_ids[i] for i in fit_idx] != fit_ids or [canonical_ids[i] for i in query_idx] != query_ids:
            raise ValueError('Archive global indices do not match fresh canonical IDs')
        folder = capsule / f'fold{fold}'
        folder.mkdir()
        np.savez_compressed(folder / 'FEATURES_ONLY.npz', X=x, ids=np.array(allowed_ids),
                            global_indices=np.array(fit_idx + query_idx), names=np.array(FEATURES))
        np.savez_compressed(folder / 'FIT_LABELS_ONLY.npz', y=y, ids=np.array(fit_ids))
        detail = trace['detail']
        if set(detail['calibration_fit_idx']) != set(fit_idx) or detail['full_data_calibration_used']:
            raise ValueError('Calibration outside current inner FIT')
        raw_scopes = [dict(name='inner_query', fit_idx=fit_idx, query_idx=query_idx, detail=detail['outer_fit'])]
        for cal in detail['calibration_trace']:
            if set(cal['fit_idx']) & set(cal['eval_idx']) or (set(cal['fit_idx']) | set(cal['eval_idx'])) != set(fit_idx):
                raise ValueError('Calibration child scope not exclusively inside FIT')
            raw_scopes.append(dict(name=cal['stage'].replace('/', '_'), fit_idx=cal['fit_idx'],
                                   query_idx=cal['eval_idx'], detail=cal['detail']))
        if len(raw_scopes) != 4:
            raise ValueError('Expected complete FIT-only threefold calibration')
        recipe = parent_metadata['source_contract']['w07_recipe']
        if sha(capsule / 'source/w07/distribution.py') != recipe['source_sha256']:
            raise ValueError('W07 source differs')
        write(folder / 'W07_RECIPE.json', recipe)
        scope_records = []
        for raw_scope in raw_scopes:
            record = dict(name=raw_scope['name'], fit_idx=raw_scope['fit_idx'], query_idx=raw_scope['query_idx'])
            raw_detail = raw_scope['detail']
            co = raw_detail['canonical_fit']
            identity = co['identity']
            canonical_fit = workspace / 'cache/canonical_data/canonical_fits' / identity[:24]
            meta = read(canonical_fit / 'FIT.json')
            expected_identity = fingerprint(dict(fit=record['fit_idx'], query=record['query_idx'],
                                                 dataset=parent_metadata['source_contract']['data_sha256'],
                                                 recipe=parent_metadata['source_contract']['canonical_recipe_hash']))
            if identity != expected_identity or meta != co or not meta['fit_labels_only'] or meta['fitted_full_data_model_loaded']:
                raise ValueError('Canonical source/role identity invalid')
            destination = folder / 'raw_scopes' / record['name']
            artifact_manifest = read(canonical_fit / 'models/ARTIFACT_MANIFEST.json')
            if sha(canonical_fit / 'models/ARTIFACT_MANIFEST.json') != meta['models_manifest_sha256']:
                raise ValueError('Canonical manifest binding invalid')
            for name, digest in artifact_manifest['models'].items():
                copy_exact(canonical_fit / 'models' / name, destination / 'T2' / name, digest)
            for name, digest in artifact_manifest['sources'].items():
                if sha(canonical / name) != digest:
                    raise ValueError('Serialized canonical model/source mismatch')
            copy_exact(canonical_fit / 'models/ARTIFACT_MANIFEST.json', destination / 'T2/ARTIFACT_MANIFEST.json')
            copy_exact(canonical_fit / 'prediction.npy', destination / 'reference/T2.npy', meta['prediction_sha256'])
            write(destination / 'T2_FIT_METADATA.json', meta)
            member_records = []
            for member in raw_detail['members']:
                if member['fit_idx'] != record['fit_idx'] or member['evaluation_labels_used']:
                    raise ValueError('W07 member role differs')
                if (set(member['inner_train_global_idx']) | set(member['inner_stop_global_idx'])) != set(record['fit_idx']):
                    raise ValueError('W07 member internal selection outside FIT')
                job = member['job']
                ident = fingerprint(dict(job=job, fit_indices=record['fit_idx'],
                                         data=parent_metadata['source_contract']['data_sha256'], source=recipe['source_sha256']))
                if ident != member['identity']:
                    raise ValueError('W07 member identity differs')
                origin = workspace / 'cache/w07_members' / ident[:24]
                current = read(origin / 'MODEL.json')
                if current != member or current['source_sha256'] != recipe['source_sha256']:
                    raise ValueError('W07 member metadata source mismatch')
                name = job['id']
                copy_exact(origin / 'weights.pt', destination / 'W07' / (name + '.pt'), current['weights_sha256'])
                write(destination / 'W07' / (name + '.json'), current)
                member_records.append(dict(job_id=name, identity=ident, weights_sha256=current['weights_sha256'],
                                           selected_epochs=current['epochs']))
            record.update(T2_identity=identity, T2_manifest_sha256=meta['models_manifest_sha256'],
                          members=member_records, fits_exclusive_current_FIT=True)
            scope_records.append(record)
        reference_origin = workspace / 'cache/w07_predictions' / detail['identity'][:24] / 'prediction.npz'
        if sha(reference_origin) != detail['prediction_sha256']:
            raise ValueError('Saved inner W07 reference hash differs')
        # This reference contains the exact current inner scope, never outer data.
        with np.load(reference_origin, allow_pickle=False) as reference:
            if reference['train_idx'].tolist() != fit_idx or reference['valid_idx'].tolist() != query_idx:
                raise ValueError('W07 stored reference scope differs')
            np.savez_compressed(folder / 'reference_W07_inner.npz', pred=reference['pred'],
                                raw=reference['raw'], t2=reference['t2'])
        # Explicitly extract only FIT-local OOF parent arrays needed by future C063.
        parent_arrays = envelope.parent / 'predictions.npz'
        if sha(parent_arrays) != parent_metadata['prediction_sha256']:
            raise ValueError('Parent envelope hash mismatch')
        with np.load(parent_arrays, allow_pickle=False) as bundle:
            if bundle['selection_train_idx'].tolist() != fit_idx:
                raise ValueError('C063 FIT parent array scope differs')
            fit_parent = bundle['selection_train_oof'].copy()
        fit_oof_trace = [t for t in parent_metadata['fit_trace'] if t['stage'].startswith('selection_train_oof/')]
        coverage = []
        for item in fit_oof_trace:
            if set(item['fit_idx']) & set(item['eval_idx']) or (set(item['fit_idx']) | set(item['eval_idx'])) != set(fit_idx):
                raise ValueError('C063 FIT parent OOF source leaked query')
            coverage.extend(item['eval_idx'])
        if len(coverage) != len(fit_idx) or set(coverage) != set(fit_idx):
            raise ValueError('C063 FIT OOF coverage incomplete')
        np.savez_compressed(folder / 'C063_FIT_PARENT_OOF.npz', parent=fit_parent, ids=np.array(fit_ids))
        write(folder / 'C063_FIT_PARENT_OOF_PROVENANCE.json', dict(
            extraction_array='selection_train_oof only; outer arrays not numerically loaded',
            source_bundle_sha256=parent_metadata['prediction_sha256'], source_envelope_sha256=sha(envelope),
            fit_ids_sha256=idsha(fit_ids), current_query_truth_absent=True, source_saved_inference_replayed=False,
            source_trace=fit_oof_trace))
        write(folder / 'SCOPE.json', dict(scope=scope['name'], fit_ids=fit_ids, query_ids=query_ids,
                                         fit_idx=fit_idx, query_idx=query_idx, raw_scopes=scope_records,
                                         calibration_shift_minutes=detail['calibration_shift_minutes'],
                                         original_W07_identity=detail['identity'], query_truth_physically_absent=True))
        provenance['folds'].append(dict(scope=scope['name'], fit_rows=1468, query_rows=368,
            fit_ids_sha256=idsha(fit_ids), query_ids_sha256=idsha(query_ids), exact_ordered_membership=True,
            top_T2_identity=scope_records[0]['T2_identity'], raw_scope_count=4,
            T2_model_artifacts_copied=44, W07_member_states_copied=52,
            calibration_exclusively_inside_FIT=True, C063_FIT_parent_OOF_source_scope_valid=True,
            C063_FIT_parent_OOF_numerical_source_replay_pending=True, original_source_metadata_sha256=sha(envelope)))
    write(capsule / 'PROVENANCE.json', provenance)
    files = {p.relative_to(capsule).as_posix(): sha(p) for p in capsule.rglob('*') if p.is_file()}
    write(capsule / 'MANIFEST.json', dict(schema='exact_repeat_inner_controls_v2', files=files,
                                        replay_entry_sha256=sha(__file__), no_full_data_teacher=True))
    write(HERE / 'PREPARATION_REPORT.json', dict(status='prepared_not_yet_replayed', capsule=str(capsule),
          capsule_manifest_sha256=sha(capsule / 'MANIFEST.json'), sources_and_models_copied_byteexact=True,
          official_csv_sha256=checked, folds=provenance['folds'], C063_training_started=False,
          query_truth_numeric_parsing=False, outer_predictions_opened=False,
          replay_entry_sha256=sha(__file__), total_capsule_bytes=sum(p.stat().st_size for p in capsule.rglob('*') if p.is_file())))
    print(json.dumps(dict(status='prepared_not_yet_replayed', report=str(HERE / 'PREPARATION_REPORT.json'))))


def forbid_fit(*args, **kwargs):
    raise RuntimeError('Training is prohibited in model-only control replay')


def replay_raw(capsule, folder, record, frames, runtime, dist):
    import numpy as np
    import torch
    query = frames(record['query_idx'])
    destination = folder / 'raw_scopes' / record['name']
    t2, parts = runtime.predict_frame(query, models=destination / 'T2', return_parts=True)
    jobs = {}
    recipe = read(folder / 'W07_RECIPE.json')
    for member in record['members']:
        pth = destination / 'W07' / (member['job_id'] + '.pt')
        checkpoint = torch.load(pth, map_location='cpu', weights_only=True)
        p = dist.validate_recipe(checkpoint['recipe'])
        net = dist._model(len(p['input_features']), np.ones((2, 2)), checkpoint['cols'], p, checkpoint['seed'])
        net.load_state_dict(checkpoint['state_dict'])
        net.eval()
        values = query[p['input_features']].to_numpy(float)
        values = (values - np.asarray(checkpoint['center'])) / np.asarray(checkpoint['scale'])
        with torch.inference_mode():
            out = np.concatenate([net(torch.tensor(values[i:i+p['batch_size']], dtype=torch.float32)).numpy()
                                  for i in range(0, len(values), p['batch_size'])])
        jobs[member['job_id']] = out[:, 0, 1] if out.ndim == 3 else out[:, 0]
    matrix = np.asarray([jobs[m['rebuilt_job']] if 'rebuilt_job' in m else parts['expert_times'][SEEDS.index(m['seed'])]
                         for m in recipe['members']], dtype=np.float64)
    roles = recipe['roles']
    raw_time = .5 * (.7 * parts['actual_baseline_time'] + .3 * matrix[roles['base6']].mean(0)) + .5 * matrix[roles['top16']].mean(0)
    raw = np.column_stack([t2[:, 0], raw_time])
    # Preserve the original runtime's Product export decimal boundary exactly.
    members = parts['expert_times']
    reconstructed_product = (parts['actual_baseline_time'] + .5 * (members[0] + members[1])) / 2
    if not np.allclose(reconstructed_product, parts['original_product_time'], rtol=0, atol=1e-10):
        raise ValueError('Product rounding/baseline formula differs')
    # References are read only after all model inference has completed.
    reference = np.load(destination / 'reference/T2.npy', allow_pickle=False)
    error = float(np.max(np.abs(t2 - reference)))
    if error > 1e-8:
        raise ValueError('T2 saved inference replay differs: ' + str(error))
    return raw, t2, dict(name=record['name'], fit_rows=len(record['fit_idx']), query_rows=len(record['query_idx']),
                         T2_saved_reference_max_abs=error, T2_saved_reference_bitwise=bool(np.array_equal(t2, reference)),
                         member_count=len(matrix), Product_round10_preserved=True,
                         T2_model_manifest_sha256=sha(destination / 'T2/ARTIFACT_MANIFEST.json'))


def replay(args):
    import numpy as np
    import pandas as pd
    import torch
    import sklearn
    import scipy
    import catboost
    from sklearn.preprocessing import StandardScaler, SplineTransformer
    from sklearn.linear_model import Ridge
    from threadpoolctl import threadpool_limits
    capsule = Path(args.capsule).resolve()
    manifest = read(capsule / 'MANIFEST.json')
    if sha(__file__) != manifest['replay_entry_sha256']:
        raise ValueError('Replay entry changed since preparation')
    for name, digest in manifest['files'].items():
        if sha(capsule / name) != digest:
            raise ValueError('Capsule hash mismatch: ' + name)
    torch.set_num_threads(1)
    runtime = module('_matched_controls_canonical_runtime', capsule / 'source/canonical/runtime.py')
    _, learners, _ = runtime.load_sources()
    dist = module('_matched_controls_w07_source', capsule / 'source/w07/distribution.py')
    # Lower-level training paths are disabled in addition to never calling them.
    for cls in [StandardScaler, SplineTransformer, Ridge, catboost.CatBoostRegressor]:
        cls.fit = forbid_fit
    for cls in [torch.optim.AdamW, torch.optim.Adam, torch.optim.SGD]:
        cls.step = forbid_fit
    torch.Tensor.backward = forbid_fit
    learners.fit_predict = forbid_fit
    learners._teacher_v16 = forbid_fit
    dist.fit_predict = forbid_fit
    dist._stage = forbid_fit
    reports = []
    folds = range(3) if args.fold == 'all' else [int(args.fold)]
    started = time.monotonic()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    for fold in folds:
        folder = capsule / f'fold{fold}'
        scope = read(folder / 'SCOPE.json')
        with np.load(folder / 'FEATURES_ONLY.npz', allow_pickle=False) as inp:
            values, ids, global_indices, names = [inp[k].copy() for k in ['X', 'ids', 'global_indices', 'names']]
        if names.tolist() != FEATURES or ids.tolist() != scope['fit_ids'] + scope['query_ids']:
            raise ValueError('Feature-only input contract differs')
        positions = {int(i): p for p, i in enumerate(global_indices)}
        def frames(indices):
            rows = [positions[int(i)] for i in indices]
            frame = pd.DataFrame(values[rows], columns=FEATURES)
            frame.insert(0, 'sample_id', ids[rows])
            if set(TARGETS) & set(frame.columns):
                raise ValueError('Truth entered inference frame')
            return frame
        raw_results = []
        with threadpool_limits(limits=1):
            for record in scope['raw_scopes']:
                raw_results.append(replay_raw(capsule, folder, record, frames, runtime, dist))
        raw, t2, _ = raw_results[0]
        shift = float(np.mean(np.concatenate([item[0][:, 1] - item[1][:, 1] for item in raw_results[1:]])))
        if abs(shift - scope['calibration_shift_minutes']) > 1e-8:
            raise ValueError('FIT-only W07 calibration replay differs')
        w07 = raw.copy()
        w07[:, 1] -= shift
        if not np.isfinite(w07).all() or (w07 <= 0).any():
            raise ValueError('Invalid W07 output')
        with np.load(folder / 'reference_W07_inner.npz', allow_pickle=False) as refs:
            errors = {k: float(np.max(np.abs(v - refs[k]))) for k, v in [('pred', w07), ('raw', raw), ('t2', t2)]}
            bitwise = {k: bool(np.array_equal(v, refs[k])) for k, v in [('pred', w07), ('raw', raw), ('t2', t2)]}
        if max(errors.values()) > 1e-8:
            raise ValueError('W07 saved inference replay differs: ' + repr(errors))
        np.savez_compressed(output / f'repeat_f{fold}_inner_controls.npz', query_ids=np.array(scope['query_ids']), T2=t2, W07=w07)
        reports.append(dict(scope=scope['scope'], fit_rows=1468, query_rows=368,
            fit_ids_sha256=idsha(scope['fit_ids']), query_ids_sha256=idsha(scope['query_ids']),
            raw_scopes=[v[2] for v in raw_results], W07_saved_reference_max_abs=errors,
            W07_saved_reference_bitwise=bitwise, FIT_only_calibration_shift_replay_difference=shift-scope['calibration_shift_minutes'],
            query_truth_absent_from_inference=True, FIT_labels_file_opened_during_replay=False,
            no_fitting=True, no_GPU=True, control_prediction_sha256=sha(output / f'repeat_f{fold}_inner_controls.npz')))
    report = dict(status='pass', capsule_manifest_sha256=sha(capsule / 'MANIFEST.json'),
        replay_entry_sha256=sha(__file__), folds=reports, elapsed_seconds=time.monotonic()-started,
        versions=dict(python=sys.version.split()[0], torch=torch.__version__, numpy=np.__version__, pandas=pd.__version__,
                      sklearn=sklearn.__version__, scipy=scipy.__version__, catboost=catboost.__version__),
        all_control_model_inputs_features_only=True, cached_predictions_used_by_models=False,
        C063_inner_head_available=False, C063_training_started=False, official_score=None,
        C063_FIT_PARENT_OOF_numerical_replay_pending=True,
        source_semantics='T2 seven/Product round10/MDV2 exact source; W07 nineteen role members plus independently replayed FIT-only calibration')
    write(output / 'REPLAY_REPORT.json', report)
    print(json.dumps(dict(status='pass', folds=len(reports), elapsed_seconds=report['elapsed_seconds'],
                          report=str(output / 'REPLAY_REPORT.json'))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--archive', required=True)
    p.add_argument('--official', required=True)
    p.add_argument('--capsule', default=str(HERE / 'capsule'))
    p.set_defaults(function=prepare)
    r = sub.add_parser('replay')
    r.add_argument('--capsule', default=str(HERE / 'capsule'))
    r.add_argument('--fold', choices=['all', '0', '1', '2'], default='all')
    r.add_argument('--output', default=str(HERE / 'replay'))
    r.set_defaults(function=replay)
    args = parser.parse_args()
    args.function(args)


if __name__ == '__main__':
    main()

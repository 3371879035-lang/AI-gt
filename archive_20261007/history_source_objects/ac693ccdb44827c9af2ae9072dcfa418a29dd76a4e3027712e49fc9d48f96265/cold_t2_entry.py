"""Exact-scope cold T2 preparation, explicit future fitting, and saved replay.

The preparation/replay commands never train. Fitting is an explicit separate
command and has not been executed in this task. All model code is archived
source copied byte-for-byte. No old fitted state or current query truth is used.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from replay_controls import FEATURES, TARGETS, SEEDS, official_input, read, write, sha, idsha, module, copy_exact


def prepare(args):
    import numpy as np
    archive, official = Path(args.archive).resolve(), Path(args.official).resolve()
    destination = Path(args.capsule).resolve()
    if destination.exists():
        raise FileExistsError('Preserve existing cold capsule; do not overwrite')
    if not str(destination).startswith(str(HERE.resolve()) + os.sep):
        raise ValueError('Cold preparation writes only to the owned directory')
    frozen = read(archive / 'frozen_repeat_20261001/reports/freeze.json')
    episode = read(archive / 'table_episode_learner_20261002/reports/PREFIT_FREEZE.json')
    hashes = {name: sha(official / name) for name in ['train_samples.csv','train_features.csv']}
    for name, digest in hashes.items():
        if digest != frozen['official_train_hashes'][name]:
            raise ValueError('Fresh official data hash differs')
    source = archive / 'frozen_repeat_20261001/cold/workspace_f0/parent_engine/canonical/canonical_source'
    source_manifest = read(source / 'SOURCE_MANIFEST.json')
    destination.mkdir(parents=True)
    for name, digest in source_manifest.items():
        copy_exact(source / name, destination / 'source/canonical' / name, digest)
    copy_exact(source / 'SOURCE_MANIFEST.json', destination / 'source/canonical/SOURCE_MANIFEST.json')
    parent_metadata = read(next((archive / 'frozen_repeat_20261001/cold/workspace_f0/cache/parents/W07b_19_unique_members_fold_internal_calibration_v1').glob('**/metadata.json')))
    recipe = parent_metadata['source_contract']['w07_recipe']
    copy_exact(archive / 'frozen_repeat_20261001/cold/workspace_f0/parent_engine/w07/source/distribution.py',
               destination / 'source/w07/distribution.py', recipe['source_sha256'])
    write(destination / 'source/w07/W07_RECIPE.json', recipe)
    old_c063 = archive / 'c063_source_inputs/extracted/c063_cold_source_20261002'
    copy_exact(old_c063 / 'src/snapshots/24ba3f6e713d67f4a44d/warm_channel_coupling.py',
               destination / 'source/c063/warm_channel_coupling.py')
    copy_exact(old_c063 / 'C063_RECIPE.json', destination / 'source/c063/C063_RECIPE.json')
    records = []
    for fold in range(3):
        scope = next(s for s in episode['scopes'] if s['name'] == f'repeat_f{fold}_inner')
        fit_ids, query_ids = list(scope['fit_ids']), list(scope['query_ids'])
        if len(fit_ids) != 1468 or len(query_ids) != 368 or set(fit_ids) & set(query_ids):
            raise ValueError('Invalid exact requested inner scope')
        x, y, _ = official_input(official, fit_ids + query_ids, fit_ids)
        folder = destination / f'fold{fold}'
        folder.mkdir()
        np.savez_compressed(folder / 'FIT.npz', X=x[:1468], y=y, ids=np.array(fit_ids), names=np.array(FEATURES))
        np.savez_compressed(folder / 'QUERY_FEATURES_ONLY.npz', X=x[1468:], ids=np.array(query_ids), names=np.array(FEATURES))
        write(folder / 'SCOPE.json', dict(scope=scope['name'], fit_ids_sha256=idsha(fit_ids), query_ids_sha256=idsha(query_ids),
                                         fit_rows=1468, query_rows=368, no_query_targets_in_fit_packet=True,
                                         role_source='exact table_episode PREFIT_FREEZE scope', historically_reused=True))
        records.append(read(folder / 'SCOPE.json'))
    file_hashes = {p.relative_to(destination).as_posix(): sha(p) for p in destination.rglob('*') if p.is_file()}
    write(destination / 'MANIFEST.json', dict(schema='exact_current_inner_cold_t2_v2', files=file_hashes,
          entry_sha256=sha(__file__), helper_sha256=sha(HERE / 'replay_controls.py'), official_csv_sha256=hashes,
          archived_fitted_weights_copied=False, query_truth_numerically_parsed=False, records=records))
    write(HERE / 'COLD_SOURCE_PREPARATION.json', dict(status='ready_source_inputs_only_no_fitting',
          capsule=str(destination), capsule_manifest_sha256=sha(destination / 'MANIFEST.json'),
          entry_sha256=sha(__file__), official_csv_sha256=hashes, exact_current_inner_roles=records,
          original_source_bytes_preserved=True, existing_fitted_weights_loaded=False, training_started=False,
          inference_started=False, GPU_used=False))
    print(json.dumps(dict(status='ready_source_inputs_only_no_fitting', report=str(HERE / 'COLD_SOURCE_PREPARATION.json'))))


def checked_capsule(args):
    root = Path(args.capsule).resolve()
    m = read(root / 'MANIFEST.json')
    if m['entry_sha256'] != sha(__file__) or m['helper_sha256'] != sha(HERE / 'replay_controls.py'):
        raise ValueError('Bound control entry changed')
    for name, digest in m['files'].items():
        if sha(root / name) != digest:
            raise ValueError('Cold source/input hash mismatch: ' + name)
    return root, m


def load_fit(folder):
    import numpy as np
    import pandas as pd
    with np.load(folder / 'FIT.npz', allow_pickle=False) as packet:
        x, y, ids, names = [packet[k].copy() for k in ['X','y','ids','names']]
    if x.shape != (1468,22) or y.shape != (1468,2) or names.tolist() != FEATURES:
        raise ValueError('FIT packet schema differs')
    frame = pd.DataFrame(x, columns=FEATURES)
    frame.insert(0, 'sample_id', ids)
    frame[TARGETS] = y
    return x, y, ids, frame


def query_frame(folder):
    import numpy as np
    import pandas as pd
    with np.load(folder / 'QUERY_FEATURES_ONLY.npz', allow_pickle=False) as packet:
        x, ids, names = [packet[k].copy() for k in ['X','ids','names']]
        if set(packet.files) != {'X','ids','names'}:
            raise ValueError('Unexpected query packet field')
    if names.tolist() != FEATURES or x.shape != (368,22):
        raise ValueError('Query feature schema differs')
    frame = pd.DataFrame(x, columns=FEATURES)
    frame.insert(0, 'sample_id', ids)
    return ids, frame


def fit_t2(args):
    """Future explicit fit only; never invoked by prepare or replay."""
    import numpy as np
    import torch
    import joblib
    from threadpoolctl import threadpool_limits
    if not args.execute_cold_fit:
        raise RuntimeError('Cold fitting was not requested by this command')
    root, manifest = checked_capsule(args)
    folder = root / f'fold{args.fold}'
    output = root / 'trained' / f'fold{args.fold}'
    if output.exists():
        raise FileExistsError('A trained or partial model must never be silently overwritten')
    models = output / 'models'
    models.mkdir(parents=True)
    torch.set_num_threads(1)
    runtime = module('_exact_cold_t2_runtime', root / 'source/canonical/runtime.py')
    v20, learners, product = runtime.load_sources()
    x, y, ids, training = load_fit(folder)
    started = time.monotonic()
    with threadpool_limits(limits=1):
        fitted = v20.V20Y().fit(training)
        joblib.dump(fitted, models / 'v20y.joblib', compress=3)
        rec = read(root / 'source/canonical/source/mdv2_recipe.json')
        _, md_meta = learners.fit_predict(rec['recipe'], x, y, x[:4], seed=rec['seed'], feature_names=FEATURES)
        rep, transform = learners._EXPORT_PREPROCESSING
        joint, duration = learners._EXPORT_TEACHER_MODELS
        joblib.dump((rep, transform, joint, duration), models / 'mdv2_preprocessing_teacher.joblib', compress=3)
        torch.save(learners._EXPORT_NEURAL, models / 'mdv2_net.pt')
        write(models / 'mdv2_bounds.json', dict(lower=(y.min(0)*.2).tolist(), upper=(y.max(0)*5).tolist()))
        p = product.validate_recipe(read(root / 'source/canonical/source/product/recipe.json'))
        positions = [FEATURES.index(name) for name in p['input_features']]
        expert_x = x[:, positions]
        epochs = read(root / 'source/canonical/source/expert_training_decisions.json')['epochs']
        lineage = read(root / 'source/canonical/source/baseline_lineage.json')
        decisions = [(seed, int(epochs[str(seed)]), False) for seed in SEEDS]
        decisions.append((260927, int(lineage['upstream_260927_epochs']), True))
        for seed, count, upstream in decisions:
            infer, _ = product._stage(expert_x, y, [1], p, seed, epochs=count)
            closure = dict(zip(infer.__code__.co_freevars, [c.cell_contents for c in infer.__closure__]))
            name = ('upstream_' if upstream else '') + 'expert_' + str(seed) + '.pt'
            torch.save(dict(state_dict=closure['model'].state_dict(), recipe=p, seed=seed, cols=[1],
                 center=expert_x.mean(0).tolist(), scale=np.where(expert_x.std(0)>1e-8,expert_x.std(0),1.).tolist(),
                 selected_epochs=count), models / name)
        runtime.seal_models(models)
    write(output / 'TRAINED_SCOPE.json', dict(status='fit_complete_replay_pending',
          required_scope=read(folder / 'SCOPE.json'), FIT_packet_sha256=sha(folder / 'FIT.npz'),
          source_capsule_manifest_sha256=sha(root / 'MANIFEST.json'), source_entry_sha256=sha(__file__),
          model_manifest_sha256=sha(models / 'ARTIFACT_MANIFEST.json'), archived_fitted_states_loaded=False,
          actual_query_truth_available=False, actual_fit_rows=1468, exact_archived_expert_epochs=decisions,
          mdv2_actual_epochs=md_meta['actual_epochs'], CPU_only=True, elapsed_seconds=time.monotonic()-started))
    print(json.dumps(dict(status='fit_complete_replay_pending', output=str(output))))


def replay(args):
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits
    root, _ = checked_capsule(args)
    folder = root / f'fold{args.fold}'
    output = root / 'trained' / f'fold{args.fold}'
    if not (output / 'TRAINED_SCOPE.json').exists():
        write(HERE / f'COLD_REPLAY_MISSING_fold{args.fold}.json', dict(status='not_run_missing_exact_FIT_model',
             required_scope=read(folder / 'SCOPE.json'), no_fitting=True, no_GPU=True,
             reason='No exact current1468FIT model is fitted. Ineligible old1468 weights are never substituted.'))
        print(json.dumps(dict(status='not_run_missing_exact_FIT_model', fold=args.fold)))
        return
    bound = read(output / 'TRAINED_SCOPE.json')
    if bound['required_scope'] != read(folder / 'SCOPE.json') or bound['FIT_packet_sha256'] != sha(folder / 'FIT.npz'):
        raise ValueError('Actual fitted membership/source differs')
    if bound['model_manifest_sha256'] != sha(output / 'models/ARTIFACT_MANIFEST.json'):
        raise ValueError('Trained model manifest differs')
    torch.set_num_threads(1)
    runtime = module('_exact_cold_t2_runtime', root / 'source/canonical/runtime.py')
    ids, query = query_frame(folder)
    with threadpool_limits(limits=1):
        prediction, parts = runtime.predict_frame(query, models=output / 'models', return_parts=True)
        second = runtime.predict_frame(query, models=output / 'models')
    if not np.array_equal(prediction, second):
        raise ValueError('Saved model replay is not deterministic')
    np.savez_compressed(output / 'QUERY_T2_PREDICTIONS.npz', query_ids=ids, T2=prediction)
    write(output / 'REPLAY_REPORT.json', dict(status='pass', exact_scope=bound['required_scope'],
          no_fit_during_replay=True, query_truth_physically_absent=True, deterministic_saved_replay_bitwise=True,
          archived_formula_and_Product_round10_preserved=True, historical_official_numeric_parity_not_claimed=True,
          prediction_sha256=sha(output / 'QUERY_T2_PREDICTIONS.npz'), official_score=None))
    print(json.dumps(dict(status='pass', report=str(output / 'REPLAY_REPORT.json'))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest='command', required=True)
    prepare_command = commands.add_parser('prepare')
    prepare_command.add_argument('--archive', required=True)
    prepare_command.add_argument('--official', required=True)
    prepare_command.add_argument('--capsule', default=str(HERE / 'cold_source_capsule'))
    prepare_command.set_defaults(function=prepare)
    fit_command = commands.add_parser('fit-t2')
    fit_command.add_argument('--capsule', default=str(HERE / 'cold_source_capsule'))
    fit_command.add_argument('--fold', required=True, choices=['0','1','2'])
    fit_command.add_argument('--execute-cold-fit', action='store_true')
    fit_command.set_defaults(function=fit_t2)
    replay_command = commands.add_parser('replay')
    replay_command.add_argument('--capsule', default=str(HERE / 'cold_source_capsule'))
    replay_command.add_argument('--fold', required=True, choices=['0','1','2'])
    replay_command.set_defaults(function=replay)
    args = p.parse_args()
    args.function(args)


if __name__ == '__main__':
    main()

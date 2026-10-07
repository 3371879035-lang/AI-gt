"""Windows launcher for sequential exact-FIT cold T2, without source edits.

Nothing trains unless `run --execute-cold-fit` is explicitly selected. `check`
only checks input/source hashes and installed versions. Training uses new private
copies and the original byte-bound cold_t2_entry.fit_t2/replay functions.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
            'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OMP_DYNAMIC'] = 'FALSE'
os.environ['MKL_DYNAMIC'] = 'FALSE'
HERE = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def absolute(value):
    path = Path(value)
    if not path.is_absolute():
        raise ValueError('An explicit absolute path is required: ' + value)
    return path.resolve()


def process_identity():
    """Own process only; record before importing any frozen training source."""
    if sys.platform != 'win32':
        raise RuntimeError('This independent launcher is restricted to Windows')
    import psutil
    own = psutil.Process(os.getpid())
    created, executable, command = own.create_time(), own.exe(), own.cmdline()
    return dict(pid=os.getpid(), parent_pid=os.getppid(), create_time_unix=created,
                create_time_utc=dt.datetime.fromtimestamp(created, dt.timezone.utc).isoformat(),
                executable=executable, command_line=command,
                captured_utc=dt.datetime.now(dt.timezone.utc).isoformat())


def verify(capsule, contract_path):
    contract = read(contract_path)
    if contract.get('schema') != 'windows_exact_fit_T2_contract_v1':
        raise ValueError('Unrecognized control contract')
    for name, expected in contract['runner_files'].items():
        if sha(HERE / name) != expected:
            raise ValueError('Bound runner changed: ' + name)
    manifest = read(capsule / 'MANIFEST.json')
    if sha(capsule / 'MANIFEST.json') != contract['capsule_manifest_sha256']:
        raise ValueError('Capsule manifest changed')
    if manifest['files'] != contract['capsule_files']:
        raise ValueError('Source/input list changed')
    allowed = set(manifest['files']) | {'MANIFEST.json'}
    if any(path.is_symlink() for path in capsule.rglob('*')):
        raise ValueError('Symlinks are prohibited in sealed source/input capsules')
    actual = {path.relative_to(capsule).as_posix() for path in capsule.rglob('*') if path.is_file()}
    if actual != allowed:
        raise ValueError('Capsule has missing or extra files, including unapproved weights')
    for name, expected in manifest['files'].items():
        path = (capsule / name).resolve()
        if not path.is_relative_to(capsule) or sha(path) != expected:
            raise ValueError('Source/input bytes differ: ' + name)
    if manifest['entry_sha256'] != sha(HERE / 'cold_t2_entry.py') or manifest['helper_sha256'] != sha(HERE / 'replay_controls.py'):
        raise ValueError('Original Dpython control entry/helper differs')
    if os.path.normcase(str(Path(sys.executable).resolve())) != os.path.normcase(contract['expected_python_executable']):
        raise ValueError('Use the explicitly bound Dpython executable')
    actual_versions = {}
    for name, expected in contract['required_versions'].items():
        actual_versions[name] = importlib.metadata.version(name)
        if actual_versions[name] != expected:
            raise ValueError(f'Unreviewed software version: {name}={actual_versions[name]} expected={expected}')
    if list(sys.version_info[:3]) != contract['python_version']:
        raise ValueError('Unreviewed Python version: ' + sys.version)
    return contract, dict(status='pass_hashes_and_software_only',
                         capsule_manifest_sha256=sha(capsule / 'MANIFEST.json'),
                         contract_sha256=sha(contract_path), python=sys.version,
                         installed_versions=actual_versions, source_imported=False,
                         training_started=False, GPU_used=False)


def restrict_cpu(core):
    if sys.platform != 'win32':
        raise RuntimeError('Actual cold control launch is restricted to Windows')
    import psutil
    own = psutil.Process(os.getpid())
    available = own.cpu_affinity()
    if core not in available:
        raise ValueError('Requested CPU core is outside this process affinity')
    own.cpu_affinity([core])
    own.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    actual_affinity, actual_priority = own.cpu_affinity(), own.nice()
    if actual_affinity != [core] or actual_priority != psutil.BELOW_NORMAL_PRIORITY_CLASS:
        raise RuntimeError('Single-core affinity or below-normal priority was not applied')
    return dict(cpu_affinity=actual_affinity, priority_class=int(actual_priority),
                priority_name='BELOW_NORMAL_PRIORITY_CLASS', CPU_only=True,
                BLAS_threads=1, torch_intraop_threads=1, torch_interop_threads=1,
                CatBoost_fit_and_predict_threads=1,
                CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES'])


def clone_sealed_inputs(capsule, destination, contract, fold):
    destination.mkdir()
    selected = {name: digest for name, digest in contract['capsule_files'].items()
                if name.startswith('source/') or name.startswith(f'fold{fold}/')}
    for name in selected:
        source, target = capsule / name, destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if sha(source) != sha(target):
            raise ValueError('Private copy differs: ' + name)
    manifest = read(capsule / 'MANIFEST.json')
    manifest['files'] = selected
    manifest['records'] = [contract['exact_roles'][int(fold)]]
    manifest['parent_capsule_manifest_sha256'] = contract['capsule_manifest_sha256']
    manifest['private_scope'] = f'repeat_f{fold}_inner'
    manifest['other_fold_label_packets_excluded'] = True
    write(destination / 'MANIFEST.json', manifest)
    return destination


def check_packets(capsule, contract, folds=range(3)):
    import numpy as np
    records = []
    for fold in folds:
        directory = capsule / f'fold{fold}'
        scope = read(directory / 'SCOPE.json')
        with np.load(directory / 'FIT.npz', allow_pickle=False) as packet:
            if set(packet.files) != {'X', 'y', 'ids', 'names'} or packet['X'].shape != (1468, 22) or packet['y'].shape != (1468, 2):
                raise ValueError('FIT packet schema differs')
            if not np.isfinite(packet['X']).all() or not np.isfinite(packet['y']).all() or (packet['y'] <= 0).any():
                raise ValueError('Invalid FIT numerical values')
            fit_ids = packet['ids'].tolist()
            names = packet['names'].tolist()
            if names != contract['feature_names']:
                raise ValueError('FIT feature order differs')
        with np.load(directory / 'QUERY_FEATURES_ONLY.npz', allow_pickle=False) as packet:
            if set(packet.files) != {'X', 'ids', 'names'} or packet['X'].shape != (368, 22) or packet['names'].tolist() != names:
                raise ValueError('Query target field, state, or wrong schema detected')
            if not np.isfinite(packet['X']).all():
                raise ValueError('Invalid query features')
            query_ids = packet['ids'].tolist()
        ids_hash = lambda ids: hashlib.sha256('\n'.join(ids).encode()).hexdigest()
        if len(set(fit_ids)) != 1468 or len(set(query_ids)) != 368 or set(fit_ids) & set(query_ids):
            raise ValueError('Invalid membership')
        if ids_hash(fit_ids) != scope['fit_ids_sha256'] or ids_hash(query_ids) != scope['query_ids_sha256']:
            raise ValueError('Packet order differs from scope')
        if scope != contract['exact_roles'][fold]:
            raise ValueError('Current GPU phase matched membership contract differs')
        records.append(dict(scope=scope['scope'], fit_ids_sha256=ids_hash(fit_ids),
                            query_ids_sha256=ids_hash(query_ids), FIT_rows=1468,
                            query_rows=368, query_target_fields_absent=True))
    return records


def imported_entry():
    spec = importlib.util.spec_from_file_location('_cpu_private_cold_entry', HERE / 'cold_t2_entry.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def install_data_and_thread_guards(entry, capsule, fold):
    """Runtime guards do not edit source bytes or alter fitted formulas."""
    import numpy as np
    import pandas as pd
    import torch
    import joblib
    import catboost
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if torch.cuda.is_initialized():
        raise RuntimeError('CUDA was unexpectedly initialized')
    runtime = entry.module('_exact_cold_t2_runtime', capsule / 'source/canonical/runtime.py')
    runtime.load_sources()
    def forbidden_reader(*args, **kwargs):
        raise RuntimeError('Dataset/CSV reader is prohibited; only sealed selected packet data is allowed')
    pd.read_csv = forbidden_reader
    runtime.read_frame = forbidden_reader
    for name in ('core', 'v20y_model'):
        module = sys.modules[name]
        for attribute in ('read_train', 'read_test'):
            if hasattr(module, attribute):
                setattr(module, attribute, forbidden_reader)
    original_predict = catboost.CatBoostRegressor.predict
    signature = inspect.signature(original_predict)
    def single_thread_predict(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        bound.arguments['thread_count'] = 1
        return original_predict(*bound.args, **bound.kwargs)
    catboost.CatBoostRegressor.predict = single_thread_predict
    stage = {'value': 'fit', 'actual_adamw_updates': 0}
    original_numpy_load, original_torch_load, original_joblib_load = np.load, torch.load, joblib.load
    models = (capsule / 'trained' / f'fold{fold}' / 'models').resolve()
    def selected_numpy_load(file, *args, **kwargs):
        wanted = 'FIT.npz' if stage['value'] == 'fit' else 'QUERY_FEATURES_ONLY.npz'
        if Path(file).resolve() != (capsule / f'fold{fold}' / wanted).resolve():
            raise RuntimeError('Unapproved numerical input load: ' + str(file))
        return original_numpy_load(file, *args, **kwargs)
    def own_model_load(original):
        def load(file, *args, **kwargs):
            path = Path(file).resolve()
            if stage['value'] != 'replay' or not path.is_relative_to(models):
                raise RuntimeError('Only just-fitted exact-scope states may be loaded during replay')
            return original(file, *args, **kwargs)
        return load
    np.load = selected_numpy_load
    torch.load = own_model_load(original_torch_load)
    joblib.load = own_model_load(original_joblib_load)
    original_step = torch.optim.AdamW.step
    def counted_step(self, *args, **kwargs):
        if stage['value'] != 'fit':
            raise RuntimeError('Optimizer updates are prohibited during saved replay')
        result = original_step(self, *args, **kwargs)
        stage['actual_adamw_updates'] += 1
        if stage.get('progress_path') is not None and stage['actual_adamw_updates'] % 128 == 0:
            write(stage['progress_path'], dict(status='fixed_source_neural_fit_in_progress',
                actual_adamw_updates=stage['actual_adamw_updates'], expected_adamw_updates=11280,
                fold=int(fold), utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                CPU_only=True, query_truth_available=False))
        return result
    torch.optim.AdamW.step = counted_step
    return stage


def worker(args):
    if not args.execute_cold_fit:
        raise RuntimeError('Explicit --execute-cold-fit is required on the private worker too')
    capsule, contract_path, directory = absolute(args.capsule), absolute(args.contract), absolute(args.fold_output)
    # Parent has made a new, empty fold directory. The child writes its identity
    # before verify/import/copy or any actual fitted source call.
    if any(directory.iterdir()):
        raise FileExistsError('Fold output must initially be empty')
    identity = process_identity()
    identity.update(kind='exact_FIT_T2_fold_worker', fold=int(args.fold),
                    runner_sha256=sha(__file__), contract_sha256=sha(contract_path),
                    capsule_manifest_sha256=sha(capsule / 'MANIFEST.json'), training_started=False)
    write(directory / 'PROCESS_OWNER.json', identity)
    started = time.monotonic()
    try:
        limits = restrict_cpu(args.cpu_core)
        contract, verification = verify(capsule, contract_path)
        private = clone_sealed_inputs(capsule, directory / 'private_capsule', contract, args.fold)
        verification['packet_roles'] = check_packets(private, contract, [int(args.fold)])
        verification['limits'] = limits
        verification['private_scope_manifest_sha256'] = sha(private / 'MANIFEST.json')
        verification['other_fold_label_packets_physically_excluded'] = True
        write(directory / 'PREFIT_VERIFIED.json', verification)
        entry = imported_entry()
        stage = install_data_and_thread_guards(entry, private, args.fold)
        stage['progress_path'] = directory / 'NEURAL_PROGRESS.json'
        write(directory / 'FIT_STARTED.json', dict(utc=dt.datetime.now(dt.timezone.utc).isoformat(),
             fold=int(args.fold), actual_source_entry_sha256=sha(HERE / 'cold_t2_entry.py'),
             frozen_source_and_configs=contract['capsule_files'], archived_weights_loaded=False,
             query_truth_physically_absent=True, limits=limits))
        bound = SimpleNamespace(capsule=str(private), fold=args.fold, execute_cold_fit=True)
        entry.fit_t2(bound)
        if stage['actual_adamw_updates'] != 11280:
            raise RuntimeError('Fixed source optimizer count differed: ' + str(stage['actual_adamw_updates']))
        stage['value'] = 'replay'
        entry.replay(bound)
        report = read(private / 'trained' / f'fold{args.fold}' / 'REPLAY_REPORT.json')
        if report['status'] != 'pass':
            raise RuntimeError('Saved-inference replay failed')
        write(directory / 'COMPLETED.json', dict(status='complete_fixed_source_fit_and_saved_replay',
             elapsed_seconds=time.monotonic()-started, fold=int(args.fold),
             source_entry_sha256=sha(HERE / 'cold_t2_entry.py'), contract_sha256=sha(contract_path),
             trained_scope_sha256=sha(private / 'trained' / f'fold{args.fold}' / 'TRAINED_SCOPE.json'),
             replay_report_sha256=sha(private / 'trained' / f'fold{args.fold}' / 'REPLAY_REPORT.json'),
             expected_neural_optimizer_updates=11280, source_epoch_schedule_fixed=True,
             actual_adamw_updates=stage['actual_adamw_updates'],
             GPU_used=False, query_truth_numerically_available=False,
             official_score=None, science_gain_or_promotion_claimed=False))
    except BaseException as exc:
        write(directory / 'FAILED.json', dict(status='failed_closed_keep_partial_artifacts',
             error_type=type(exc).__name__, error=str(exc), elapsed_seconds=time.monotonic()-started,
             no_automatic_retry=True, no_substitute_archived_model=True))
        raise


def run(args):
    if not args.execute_cold_fit:
        raise RuntimeError('Explicit --execute-cold-fit is required')
    capsule, contract_path, output = absolute(args.capsule), absolute(args.contract), absolute(args.output_root)
    if output.is_relative_to(capsule) or capsule.is_relative_to(output):
        raise ValueError('Run output must be separate from the frozen capsule')
    output.mkdir(parents=True, exist_ok=False)
    identity = process_identity()
    identity.update(kind='sequential_exact_FIT_T2_CPU_controller', runner_sha256=sha(__file__),
                    contract_sha256=sha(contract_path), training_started=False,
                    no_parallel_fold_workers=True)
    write(output / 'PROCESS_OWNER.json', identity)
    try:
        limits = restrict_cpu(args.cpu_core)
        _, verification = verify(capsule, contract_path)
        write(output / 'LAUNCH_VERIFIED.json', dict(verification=verification, limits=limits))
        folds = ['0', '1', '2'] if args.fold == 'all' else [args.fold]
        for fold in folds:
            directory = output / f'fold{fold}'
            directory.mkdir()
            command = [sys.executable, '-X', 'utf8', '-B', str(Path(__file__).resolve()),
                       '_worker', '--capsule', str(capsule), '--contract', str(contract_path),
                       '--fold', fold, '--fold-output', str(directory), '--cpu-core', str(args.cpu_core),
                       '--execute-cold-fit']
            # stdout/stderr live outside the initially empty worker directory.
            write(output / f'fold{fold}_COMMAND.json', dict(command=command, shell=False,
                  runner_sha256=sha(__file__), contract_sha256=sha(contract_path)))
            with (output / f'fold{fold}.stdout.log').open('wb') as stdout, (output / f'fold{fold}.stderr.log').open('wb') as stderr:
                process = subprocess.Popen(command, stdout=stdout, stderr=stderr, cwd=HERE, env=os.environ.copy(), shell=False, creationflags=subprocess.CREATE_NO_WINDOW)
                write(output / f'fold{fold}_CHILD_PID.json', dict(pid=process.pid,
                      process_owner_receipt=str(directory / 'PROCESS_OWNER.json'),
                      no_unowned_process_operations=True))
                code = process.wait()
            if code != 0 or not (directory / 'COMPLETED.json').exists():
                raise RuntimeError(f'Fold {fold} failed; exit={code}. Keep partial artifacts; no retry.')
        write(output / 'COMPLETED.json', dict(status='all_requested_folds_complete', folds=folds,
              one_CPU_core=True, sequential_folds=True, GPU_used=False, official_score=None,
              expected_neural_optimizer_updates=11280*len(folds),
              source_only_fixed_epoch_cold_rebuild=True,
              no_archived_fitted_state_loaded=True))
    except BaseException as exc:
        write(output / 'FAILED.json', dict(status='failed_closed', error_type=type(exc).__name__,
                                         error=str(exc), no_automatic_retry=True))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    check = sub.add_parser('check')
    check.add_argument('--capsule', required=True)
    check.add_argument('--contract', required=True)
    check.add_argument('--report', required=True)
    execute = sub.add_parser('run')
    execute.add_argument('--capsule', required=True)
    execute.add_argument('--contract', required=True)
    execute.add_argument('--output-root', required=True)
    execute.add_argument('--fold', choices=['all', '0', '1', '2'], default='all')
    execute.add_argument('--cpu-core', required=True, type=int)
    execute.add_argument('--execute-cold-fit', action='store_true')
    child = sub.add_parser('_worker')
    child.add_argument('--capsule', required=True)
    child.add_argument('--contract', required=True)
    child.add_argument('--fold-output', required=True)
    child.add_argument('--fold', choices=['0', '1', '2'], required=True)
    child.add_argument('--cpu-core', required=True, type=int)
    child.add_argument('--execute-cold-fit', action='store_true')
    args = parser.parse_args()
    if args.command == 'check':
        capsule = absolute(args.capsule)
        contract, result = verify(capsule, absolute(args.contract))
        result['packet_roles'] = check_packets(capsule, contract)
        result['own_process'] = process_identity()
        write(absolute(args.report), result)
        print(json.dumps(dict(status=result['status'], training_started=False)))
    elif args.command == 'run':
        run(args)
    else:
        worker(args)


if __name__ == '__main__':
    main()

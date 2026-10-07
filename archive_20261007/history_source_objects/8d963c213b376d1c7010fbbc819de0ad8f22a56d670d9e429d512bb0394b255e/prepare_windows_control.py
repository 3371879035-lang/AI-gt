"""Build and audit an independent Windows CPU adapter; no fitting/install/transfer."""
from __future__ import annotations
import ast
import datetime as dt
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def main():
    from packaging.requirements import Requirement
    from packaging.markers import default_environment
    linux_delivery = read(HERE/'LINUX_T2_DELIVERY.json')
    for name, expected in linux_delivery['files_sha256'].items():
        if sha(HERE/name) != expected:
            raise ValueError('Frozen Linux delivery changed: '+name)
    old_fail_hash = sha(HERE/'SCOPE_CHECK_FAILED.json')
    if old_fail_hash != linux_delivery['old_scope_failure_receipt_sha256']:
        raise ValueError('Original failed scope receipt changed')
    linux = read(HERE/'LINUX_T2_CONTRACT.json')
    source = (HERE/'linux_t2_runner.py').read_text(encoding='utf-8')
    source = source.replace('Reviewed launcher for sequential exact-FIT cold T2, without source edits.',
                            'Windows launcher for sequential exact-FIT cold T2, without source edits.')
    first = source.index('def process_identity():')
    last = source.index('\n\ndef verify(', first)
    source = source[:first] + '''def process_identity():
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
''' + source[last:]
    source = source.replace("linux_exact_fit_T2_contract_v1", "windows_exact_fit_T2_contract_v1")
    needle = "    actual_versions = {}\n"
    if source.count(needle) != 1:
        raise ValueError('Unexpected version verifier structure')
    source = source.replace(needle, "    if os.path.normcase(str(Path(sys.executable).resolve())) != os.path.normcase(contract['expected_python_executable']):\n        raise ValueError('Use the explicitly bound Dpython executable')\n" + needle)
    first = source.index('def restrict_cpu(core):')
    last = source.index('\n\ndef clone_sealed_inputs(', first)
    source = source[:first] + '''def restrict_cpu(core):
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
''' + source[last:]
    needle = "subprocess.Popen(command, stdout=stdout, stderr=stderr, cwd=HERE, env=os.environ.copy())"
    if source.count(needle) != 1:
        raise ValueError('Unexpected child launch structure')
    source = source.replace(needle, "subprocess.Popen(command, stdout=stdout, stderr=stderr, cwd=HERE, env=os.environ.copy(), shell=False, creationflags=subprocess.CREATE_NO_WINDOW)")
    destination = HERE/'windows_t2_runner.py'
    if destination.exists():
        raise FileExistsError('Never overwrite a prepared Windows source adapter')
    destination.write_text(source, encoding='utf-8')
    ast.parse(source)
    needed, queue, requirements = {}, ['numpy','pandas','scipy','scikit-learn','catboost','torch','joblib','threadpoolctl','psutil'], {}
    env = default_environment()
    env['extra'] = ''
    while queue:
        name = queue.pop(0)
        canonical = name.lower().replace('_','-')
        if canonical in needed:
            continue
        dist = metadata.distribution(name)
        canonical = dist.metadata['Name'].lower().replace('_','-')
        needed[canonical] = dist.version
        requirements[canonical] = list(dist.requires or [])
        for text in dist.requires or []:
            requirement = Requirement(text)
            if requirement.marker is None or requirement.marker.evaluate(env):
                queue.append(requirement.name)
    contract = json.loads(json.dumps(linux))
    contract['schema'] = 'windows_exact_fit_T2_contract_v1'
    contract['created_utc'] = dt.datetime.now(dt.timezone.utc).isoformat()
    contract['runner_files'] = {name:sha(HERE/name) for name in ['windows_t2_runner.py','cold_t2_entry.py','replay_controls.py']}
    contract['required_versions'] = dict(sorted(needed.items()))
    contract['expected_python_executable'] = str(Path(sys.executable).resolve())
    contract['software_source'] = 'Existing local Dpython installed metadata, Windows dependency markers selected, no package install'
    contract['Windows_runtime_compatibility_tested'] = False
    contract['Windows_source_adapter_parent_Linux_runner_sha256'] = sha(HERE/'linux_t2_runner.py')
    contract['Windows_source_adapter_parent_Linux_contract_sha256'] = sha(HERE/'LINUX_T2_CONTRACT.json')
    contract['training'].pop('nice')
    contract['training']['priority_name'] = 'BELOW_NORMAL_PRIORITY_CLASS'
    contract['training']['hidden_child_console'] = True
    contract['execution_status'] = 'Windows_prepared_only_no_training_no_GPU_no_transfer_no_install'
    contract['model_roles']['source_faithful_new_cold_T2_control'] = True
    contract['model_roles']['is_GPU_model'] = False
    contract['model_roles']['is_old_parent_or_full2754_teacher'] = False
    write(HERE/'WINDOWS_T2_CONTRACT.json', contract)
    (HERE/'WINDOWS_T2_REQUIREMENTS.lock').write_text('\n'.join(f'{name}=={version}' for name,version in sorted(needed.items()))+'\n', encoding='utf-8')
    write(HERE/'WINDOWS_T2_DEPENDENCIES.json',dict(status='existing_Dpython_installed_metadata_no_install',
        Python=sys.version, executable=sys.executable, direct_runtime_dependencies={name:metadata.version(name) for name in ['numpy','pandas','scipy','scikit-learn','catboost','torch','joblib','threadpoolctl','psutil']},
        Windows_marker_transitive_pins=dict(sorted(needed.items())), distribution_requires=requirements,
        no_install_needed_for_current_Dpython=True, Linux_venv_not_used=True,
        no_external_weights_data_or_API=True, CPU_torch_only=True,
        contract_sha256=sha(HERE/'WINDOWS_T2_CONTRACT.json'), requirements_lock_sha256=sha(HERE/'WINDOWS_T2_REQUIREMENTS.lock')))
    write(HERE/'WINDOWS_SOURCE_ADAPTER_DIFF.json',dict(status='new_separate_platform_adapter_only',
        original_Linux_runner_sha256=sha(HERE/'linux_t2_runner.py'), Windows_runner_sha256=sha(destination),
        changes=['independent Windows contract schema','psutil own-only process identity','bind explicit Dpython exe','Windows own CPU affinity1core with readback','BELOW_NORMAL_PRIORITY_CLASS with readback','CREATE_NO_WINDOW clean child'],
        unchanged=['unmodified cold_t2_entry fit/replay calls','source/input bytes and exact scopes','perfold private capsule excludes otherFIT labels','strict schema/reader/model load guards','CatBoost/Torch/BLAS thread1 adapters','actual successful AdamWstep count11280perfold','sequential clean child3fold','source/config/model/replay receipts','noauto retry and retain failures'],
        original_frozen_files_unchanged=True, no_training=True))
    for name, expected in linux_delivery['files_sha256'].items():
        if sha(HERE/name) != expected:
            raise ValueError('Frozen Linux delivery changed during Windows preparation: '+name)
    if sha(HERE/'cold_source_capsule/MANIFEST.json') != linux_delivery['original_capsule_manifest_sha256'] or sha(HERE/'SCOPE_CHECK_FAILED.json') != old_fail_hash:
        raise ValueError('Frozen input or failure receipt changed')
    print(json.dumps(dict(status='Windows_prepared_only', packages=len(needed),
                         runner_sha256=sha(destination), contract_sha256=sha(HERE/'WINDOWS_T2_CONTRACT.json'))))


if __name__ == '__main__':
    main()

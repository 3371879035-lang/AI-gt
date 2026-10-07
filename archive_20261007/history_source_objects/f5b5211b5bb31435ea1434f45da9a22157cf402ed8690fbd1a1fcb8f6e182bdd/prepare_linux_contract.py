"""Preparation-only audit and version contract; never train, install or transfer."""
from __future__ import annotations
import ast
import datetime as dt
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
CAPSULE = HERE / 'cold_source_capsule'
GPU_PHASE = HERE.parent / 'conditional_energy_v2'
DIRECT = ['numpy','pandas','scipy','scikit-learn','catboost','torch','joblib','threadpoolctl']
FEATURES = ['air_volume','cold_air_press','hot_air_press','oxygen','hot_air_temp','coal_rate','humidity','gas_rate','furnace_top_press','upper_press_diff','lower_press_diff','total_press_diff','air_press_ratio','furnace_top_temp_avg','air_speed','furnace_throat_temp','pig','all_quality','consumption','fuel_rate','coke_rate','spout_no']
PACKET_KEYS = {'schema','scope','fit_x22','fit_y_z','fit_y_physical','query_x22',
               'fit_ids','query_ids','target_mean','target_std','fit_units','feature_names',
               'target_names','transforms','provenance','query_truth_physically_absent'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def main():
    import numpy as np
    import torch
    from packaging.requirements import Requirement
    from packaging.markers import default_environment
    master = read(CAPSULE / 'MANIFEST.json')
    before_manifest_hash = sha(CAPSULE / 'MANIFEST.json')
    for name, expected in master['files'].items():
        if sha(CAPSULE / name) != expected:
            raise ValueError('Frozen capsule changed: ' + name)
    if sha(HERE/'cold_t2_entry.py') != master['entry_sha256'] or sha(HERE/'replay_controls.py') != master['helper_sha256']:
        raise ValueError('Dpython control entry/helper changed')
    gpu_manifest = read(GPU_PHASE / 'PACKETS.json')
    comparisons = []
    for fold, expected in enumerate(gpu_manifest['entries']):
        packet_file = GPU_PHASE / 'input_packets' / expected['file']
        if sha(packet_file) != expected['sha256']:
            raise ValueError('GPU phase packet bytes changed')
        packet = torch.load(packet_file, map_location='cpu', weights_only=True)
        if set(packet) != PACKET_KEYS or packet['schema'] != 'conditional_energy_FIT_only_packet_v2' or packet['query_truth_physically_absent'] is not True:
            raise ValueError('GPU packet has an unapproved field or query truth')
        if set(packet['transforms']) != {'feature_mean','feature_std','skipped_indices','numeric_clip','spout_encoding','FIT_only'} or packet['transforms']['FIT_only'] is not True:
            raise ValueError('Unexpected GPU transform metadata')
        if set(packet['provenance']) != {'source_packet_sha256','official_provenance_review_sha256','source_FIT_ids_sha256','source_FIT_feature_array_sha256','legacy_model_optimizer_sampler_banks_discarded'} or packet['provenance']['legacy_model_optimizer_sampler_banks_discarded'] is not True:
            raise ValueError('Unexpected GPU provenance metadata')
        folder = CAPSULE / f'fold{fold}'
        with np.load(folder / 'FIT.npz', allow_pickle=False) as fit:
            if set(fit.files) != {'X','y','ids','names'}:
                raise ValueError('Unexpected FIT fields')
            fit_ids, y = fit['ids'].tolist(), fit['y'].copy()
            if fit['names'].tolist() != FEATURES or fit['X'].shape != (1468,22) or y.shape != (1468,2):
                raise ValueError('FIT schema differs')
        with np.load(folder / 'QUERY_FEATURES_ONLY.npz', allow_pickle=False) as query:
            if set(query.files) != {'X','ids','names'} or query['X'].shape != (368,22):
                raise ValueError('Query truth field or wrong schema detected')
            query_ids = query['ids'].tolist()
        if fit_ids != packet['fit_ids'] or query_ids != packet['query_ids']:
            raise ValueError('Cold control/GPU phase ordered membership mismatch')
        physical = packet['fit_y_physical'].numpy()
        exact_y = bool(np.array_equal(y, physical))
        float32_y = bool(np.array_equal(y.astype(np.float32).astype(np.float64), physical))
        if not exact_y and not float32_y:
            raise ValueError('FIT physical supervision mismatch exceeds exact source FP32 conversion')
        comparisons.append(dict(scope=packet['scope'], FIT_rows=1468, query_rows=368,
            ordered_FIT_IDs_exact=True, ordered_query_IDs_exact=True,
            fit_ids_sha256=hashlib.sha256('\n'.join(fit_ids).encode()).hexdigest(),
            query_ids_sha256=hashlib.sha256('\n'.join(query_ids).encode()).hexdigest(),
            query_target_fields_physically_absent=True, GPU_packet_sha256=sha(packet_file),
            cold_FIT_packet_sha256=sha(folder/'FIT.npz'), cold_query_packet_sha256=sha(folder/'QUERY_FEATURES_ONLY.npz'),
            FIT_physical_targets_exact_float64=exact_y,
            FIT_physical_targets_exact_after_source_FP32_conversion=float32_y,
            FIT_physical_target_max_abs_difference=float(np.max(np.abs(y-physical))),
            feature_encoding_note='T2 uses official raw22 with source FIT-only transformations; GPU phase uses its frozen FP32-normalized21+spout0/1. IDs/order are exact; feature encodings are intentionally source-specific.'))
    env = default_environment()
    env.update(sys_platform='linux', platform_system='Linux', platform_machine='x86_64', extra='')
    needed, queue, missing, requirements = {}, list(DIRECT), {}, {}
    while queue:
        name = queue.pop(0)
        canonical = name.lower().replace('_','-')
        if canonical in needed or canonical in missing:
            continue
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            missing[canonical] = 'Not installed in Dpython; no version invented'
            continue
        canonical = dist.metadata['Name'].lower().replace('_','-')
        needed[canonical] = dist.version
        requirements[canonical] = list(dist.requires or [])
        for text in dist.requires or []:
            req = Requirement(text)
            if req.marker is None or req.marker.evaluate(env):
                queue.append(req.name)
    if missing:
        raise RuntimeError('Unresolved Linux-marker software dependencies: '+json.dumps(missing))
    ast.parse((HERE/'linux_t2_runner.py').read_text(encoding='utf-8'))
    roles = master['records']
    contract = dict(schema='linux_exact_fit_T2_contract_v1', created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        runner_files={name:sha(HERE/name) for name in ['linux_t2_runner.py','cold_t2_entry.py','replay_controls.py']},
        capsule_manifest_sha256=before_manifest_hash, capsule_files=master['files'],
        required_versions=dict(sorted(needed.items())), python_version=list(sys.version_info[:3]),
        software_source='Dpython installed distribution metadata, Linux markers selected, no package download',
        feature_names=FEATURES, exact_roles=roles, GPU_phase_ordered_membership_comparisons=comparisons,
        official_csv_sha256=master['official_csv_sha256'],
        training=dict(CPU_only=True, threads=1, CPU_affinity_count=1, nice=10, sequential_folds=True,
            Product_fixed_seed_epochs=[[260927,205],[260928,140],[260931,195],[260932,275],[260933,290],[260934,125],[260927,290]],
            MDV2_seed=260926, MDV2_epochs=360, MDV2_width=128, MDV2_depth=2,
            batch_size=256, expected_actual_AdamW_steps_per_fold=11280, total_expected_actual_AdamW_steps=33840,
            source_entry='unmodified cold_t2_entry.fit_t2 followed by unmodified saved-source replay',
            runtime_only_adapters=['set Torch interop=1','force CatBoost.predict thread_count=1','deny CSV/full-data loaders','allow np.load only selected FIT during fitting and only query-features during replay','load torch/joblib states only from just-fitted models during replay','count AdamW.step and reject replay updates'],
            no_intra_epoch_resume_implemented=True, no_automatic_retry=True,
            saved_models_are_inference_state_only=True),
        model_roles=dict(no_archived_weights_or_teacher=True, no_exact_current_FIT_previously_completed_model_confirmed=True,
            valid_cold_rebuild=True, query_labels_absent_in_selected_private_scope=True,
            master_has_3_role_specific_FIT_packets_but_worker_private_copy_excludes_other_fold_FIT_labels=True),
        execution_status='prepared_only_no_training_no_GPU_no_transfer_no_install',
        Linux_runtime_compatibility_tested=False, Linux_same_version_wheel_availability_tested=False,
        cross_platform_bitwise_or_historical_score_parity_claimed=False)
    write(HERE/'LINUX_T2_CONTRACT.json', contract)
    pins='\n'.join(f'{name}=={version}' for name,version in sorted(needed.items()))+'\n'
    (HERE/'LINUX_T2_REQUIREMENTS.lock').write_text(pins,encoding='utf-8')
    dependencies = dict(status='installed_metadata_captured_no_install', Python=sys.version,
        direct_runtime_dependencies={name:metadata.version(name) for name in DIRECT},
        Linux_marker_transitive_pins=dict(sorted(needed.items())), distribution_requires=requirements,
        platform_note='Local Windows CPython3.14.3 versions only. A Linux CPython3.14.3 x86_64 venv and compatible same-version CPU wheels must exist before run. Availability and ABI not tested.',
        CPU_torch_only='torch2.11.0+cpu: no CUDA wheel or external weights needed',
        no_query_weights_or_external_dataset_dependencies=True,
        lock_sha256=sha(HERE/'LINUX_T2_REQUIREMENTS.lock'),
        contract_sha256=sha(HERE/'LINUX_T2_CONTRACT.json'))
    write(HERE/'LINUX_T2_DEPENDENCIES.json',dependencies)
    if sha(CAPSULE/'MANIFEST.json') != before_manifest_hash:
        raise ValueError('Frozen capsule manifest changed during preparation')
    write(HERE/'LINUX_T2_PREPARATION.json',dict(status='reviewable_runner_and_contract_ready_not_launched',
        contract_sha256=sha(HERE/'LINUX_T2_CONTRACT.json'), runner_sha256=sha(HERE/'linux_t2_runner.py'),
        dependency_report_sha256=sha(HERE/'LINUX_T2_DEPENDENCIES.json'),
        frozen_master_capsule_manifest_sha256=before_manifest_hash, frozen_capsule_unchanged=True,
        ordered_membership_comparisons=comparisons, no_training=True, no_GPU=True, no_install=True, no_transfer=True,
        static_parse_pass=True, Linux_execution_not_tested=True,
        current_strong_control_scientifically_complete=False))
    print(json.dumps(dict(status='prepared_only', pinned_packages=len(needed), exact_ordered_scope_matches=len(comparisons),
                         contract_sha256=sha(HERE/'LINUX_T2_CONTRACT.json'))))


if __name__ == '__main__':
    main()

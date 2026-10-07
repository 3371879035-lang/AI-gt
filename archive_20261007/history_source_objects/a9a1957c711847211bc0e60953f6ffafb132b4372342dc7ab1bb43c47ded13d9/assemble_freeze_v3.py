"""Pure metadata preparation and reviewed policy adoption; never runs a model.

prepare creates nine immutable initial jobs and eighteen static continuations.
finalize requires the actual root/deployment gates and local metric-binding JSON.
It never opens a metric array or sends a network request.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import sys

HERE = Path(__file__).resolve().parent
POLICY = HERE.parent / 'policy_evolution_v1'
INPUTS = HERE / 'freeze_inputs_v3'
REMOTE_ROOT = '/home/ubuntu/ai_gt_gpu_20261003/model_dream_cycle_v1'
REMOTE_PYTHON = '/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python'
REMOTE_FREEZE = REMOTE_ROOT + '/FREEZE_v3.json'
METHODS = ('nca_full', 'nca_sns50', 'tabm_mini_deepen')
PROTOCOL = {'initialization': 'cold', 'minimum_updates': 6000,
            'segment_targets': [6000, 12000, 20000],
            'checkpoint_steps': [0, 500, 2000, 6000, 12000, 20000]}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
        ensure_ascii=False, allow_nan=False).encode('utf-8')).hexdigest()

def read(path):
    path = Path(path)
    assert path.is_absolute() and not path.is_symlink()
    return json.loads(path.read_text(encoding='utf-8-sig'))

def write_new(path, value):
    path = Path(path)
    assert not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as file:
        file.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    return sha(path)

def source_bindings():
    prepared = read(HERE / 'private_capsules_v3/PREPARED.json')
    sources = None
    for descriptor in prepared['capsules']:
        cap = Path(descriptor['capsule'])
        assert not cap.is_symlink() and not any(p.is_symlink() for p in cap.rglob('*'))
        assert sha(cap / 'CAPSULE.json') == descriptor['manifest_sha256']
        assert sha(cap / 'input_packet.pt') == descriptor['packet_sha256']
        manifest = read(cap / 'CAPSULE.json')
        if sources is None:
            sources = manifest['source_hashes']
        assert manifest['source_hashes'] == sources
        assert manifest['plan']['protocol'] == PROTOCOL
        assert manifest['plan']['methods'] == list(METHODS)
        assert manifest['packet']['FIT_rows'] == 1468 and manifest['packet']['query_rows'] == 368
        assert manifest['packet']['query_truth_physically_absent'] is True
        inventory = {p.relative_to(cap).as_posix() for p in cap.rglob('*') if p.is_file()}
        assert inventory == set(sources) | {'CAPSULE.json', 'input_packet.pt'}
        for name, digest in sources.items():
            assert sha(cap / name) == sha(HERE / name) == digest
    contract = read(HERE / 'ROOT_CONTROLLER_ENGINEERING_REVIEW_v2.json')
    controllers = contract['controller_source_hashes']
    for name, digest in controllers.items():
        assert sha(HERE / name) == digest
    return prepared, sources, controllers

def prepare():
    assert not INPUTS.exists(), 'Prepared jobs are immutable; no silent rewrite'
    prepared, sources, controllers = source_bindings()
    gate_path = HERE / 'cuda_engineering_receipts_v2/CUDA_GATE.json'
    gate = read(gate_path)
    assert gate['passed'] is True and gate['worker_source_hashes'] == sources
    assert gate['actual_engineering_AdamW_updates'] == gate['actual_backward_calls'] == 9
    initial = {}
    continuations = {}
    for fold, descriptor in enumerate(prepared['capsules']):
        scope = descriptor['scope']
        assert scope == 'repeat_f' + str(fold) + '_inner'
        capsule = REMOTE_ROOT + '/capsules_v3/' + scope
        worker = capsule + '/research_worker.py'
        for method in METHODS:
            chain = scope + '_' + method
            continuations[chain] = {}
            for target in PROTOCOL['segment_targets']:
                name = chain + '__to' + str(target).zfill(5)
                remote_job = REMOTE_ROOT + '/jobs/' + name + '.json'
                job = {'schema': 'model_dream_worker_job_v1', 'chain': chain,
                    'scope': scope, 'method': method, 'seed': 263103 + fold,
                    'target_steps': target, 'capsule': capsule,
                    'output': REMOTE_ROOT + '/results/' + name,
                    'device': 'cuda:0', 'threads': 2, 'resume': None}
                argv = [REMOTE_PYTHON, '-X', 'utf8', '-B', worker,
                        '--job', remote_job, '--freeze', REMOTE_FREEZE,
                        '--freeze-sha', '{freeze_sha256}']
                if target == 6000:
                    local_job = INPUTS / 'initial_jobs' / (name + '.json')
                    digest = write_new(local_job, job)
                    initial[chain] = {'job_path': str(local_job), 'job_sha256': digest,
                                     'argv': argv, 'argv_sha256': canonical(argv)}
                else:
                    argv_template = [REMOTE_PYTHON, '-X', 'utf8', '-B', worker,
                        '--job', '{job}', '--freeze', '{freeze}', '--freeze-sha', '{freeze_sha256}']
                    continuations[chain][str(target)] = {'job': job,
                        'template_sha256': canonical(job), 'remote_job_path': remote_job,
                        'argv_template': argv_template,
                        'argv_template_sha256': canonical(argv_template)}
    assert len(initial) == 9 and sum(len(v) for v in continuations.values()) == 18
    evidence = HERE / 'STUDY_EVIDENCE_v3.json'
    manifest = {'schema': 'future_freeze_v1', 'study_schema': 'model_dream_source_freeze_v1',
        'status': 'preparing', 'research_authorized': False, 'source_freeze_is_new': True,
        'protocol': PROTOCOL, 'methods': list(METHODS), 'max_workers': 8,
        'threads_per_worker': 2, 'total_update_budget': 180000,
        'minimum_nine_chain_updates': 54000,
        'parent_freeze_sha256': prepared['parent_freeze_sha256'],
        'study_evidence_sha256': sha(evidence), 'worker_source_hashes': sources,
        'controller_source_hashes': controllers,
        'capsules': {d['scope']: {'manifest_sha256': d['manifest_sha256'],
            'packet_sha256': d['packet_sha256']} for d in prepared['capsules']},
        'initial_jobs': initial, 'continuation_templates': continuations,
        'worker_choice': {'chosen_workers': 8, 'engineering_evidence_sha256': sha(gate_path),
            'measured_useful_throughput_choice': True,
            'basis': 'Root selected eight useful fixed-chain workers from short engineering measurements and 16CPU/two-thread resource limit.',
            'one_vs_eight_compared': False, 'optimal_workers_proven': False,
            'full_first_method_library_warmup_bias': True,
            'concurrent_throughput_measured': False, 'additional_models_for_memory_filling': False},
        'transport': {'remote_root': REMOTE_ROOT, 'remote_python': REMOTE_PYTHON,
            'remote_freeze': REMOTE_FREEZE, 'task_transport_sha256': sha(HERE.parent / 'remote.py')},
        'gates': {'engineering_cuda': {'path': REMOTE_ROOT + '/gates/CUDA_GATE_v3.json',
            'local_path': str(gate_path), 'sha256': sha(gate_path),
            'original_remote_path': '/home/ubuntu/ai_gt_gpu_20261003/model_dream_cycle_v2/engineering_cuda_v2/CUDA_GATE.json'}},
        'local_metric_bindings_sha256': None,
        'scientific_limits': 'LOCAL reused-inner exploration; known mechanisms with a new cold start/support exposure contrast and existing Mini deepening. No official superiority claim.'}
    output = INPUTS / 'PREPARED_MANIFEST.json'
    print(json.dumps({'prepared_manifest': str(output), 'sha256': write_new(output, manifest),
                      'research_updates': 0, 'policy_adoption_performed': False}))

def finalize(root_review_path, deployment_path, metric_bindings_path, output):
    prepared, sources, controllers = source_bindings()
    manifest = read(INPUTS / 'PREPARED_MANIFEST.json')
    assert manifest['worker_source_hashes'] == sources
    assert manifest['controller_source_hashes'] == controllers
    root = read(root_review_path)
    deployment = read(deployment_path)
    assert root['passed'] is True and root['live_research_launch_authorized'] is True
    assert root['worker_source_hashes'] == sources
    assert deployment['passed'] is True
    if 'worker_source_hashes' in deployment:
        assert deployment['worker_source_hashes'] == sources
    if 'controller_source_hashes' in root:
        assert root['controller_source_hashes'] == controllers
    bindings = read(metric_bindings_path)
    assert set(bindings) == {'schema', 'scopes'}
    assert bindings['schema'] == 'local_own_inner_metric_bindings_v1'
    assert set(bindings['scopes']) == set(manifest['capsules'])
    for scope, record in bindings['scopes'].items():
        assert set(record) == {'path', 'sha256'}
        metric = Path(record['path'])
        assert metric.is_absolute() and metric.parent.name == 'metric_only' and metric.name == scope + '.npz'
        # Metadata only: this assembler never opens or hashes referenced label arrays.
        assert len(record['sha256']) == 64
    remote_gates = {'root_review': 'ROOT_NEW_SOURCE_LIVE_REVIEW_v1.json',
                    'deployment': 'ROOT_DEPLOYMENT_GATE_v1.json'}
    for name, path in [('root_review', root_review_path), ('deployment', deployment_path)]:
        manifest['gates'][name] = {'path': REMOTE_ROOT + '/gates/' + remote_gates[name],
                                  'local_path': str(Path(path)), 'sha256': sha(path)}
    gate = manifest['gates']['engineering_cuda']
    assert sha(gate['local_path']) == gate['sha256']
    assert read(gate['local_path'])['worker_source_hashes'] == sources
    for chain, spec in manifest['initial_jobs'].items():
        assert sha(spec['job_path']) == spec['job_sha256']
        assert canonical(spec['argv']) == spec['argv_sha256']
        assert read(spec['job_path'])['chain'] == chain
    manifest.update(status='valid', research_authorized=True,
                    local_metric_bindings_sha256=sha(metric_bindings_path))
    output = Path(output)
    assert output.resolve().parent == HERE and output.name == 'FREEZE_v3.json'
    spec = importlib.util.spec_from_file_location('reviewed_policy_dispatch', POLICY / 'dispatch_adapter.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Actual existing deployment decision and dispatch adapter are consumed here.
    digest = module.prepare_future_freeze(manifest, output)
    frozen = read(output)
    assert frozen['policy_evolution_adopted'] is True
    assert 'metric_only' not in json.dumps(frozen), 'Only local metric JSON hash enters the uploaded freeze'
    print(json.dumps({'source_freeze': str(output), 'sha256': digest,
                      'policy_evolution_adopted': True, 'research_updates': 0,
                      'research_launch_performed': False}))

def main():
    assert Path(sys.executable).resolve() == Path('D:/python/python.exe').resolve()
    assert sys.flags.utf8_mode and sys.flags.dont_write_bytecode
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('prepare')
    finish = sub.add_parser('finalize')
    finish.add_argument('--root-review', required=True)
    finish.add_argument('--deployment', required=True)
    finish.add_argument('--metric-bindings', required=True)
    finish.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare()
    else:
        finalize(args.root_review, args.deployment, args.metric_bindings, args.output)

if __name__ == '__main__':
    main()

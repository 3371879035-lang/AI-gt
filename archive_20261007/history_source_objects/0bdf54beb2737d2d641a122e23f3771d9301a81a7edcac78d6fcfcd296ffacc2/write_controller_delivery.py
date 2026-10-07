"""Write immutable local engineering delivery metadata, without launch or truth."""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(name, obj):
    path = HERE / name
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
    return {'path': str(path), 'sha256': sha(path)}

def main():
    assert str(Path(sys.executable).resolve()).lower() == r'd:\python\python.exe'
    assert sys.flags.utf8_mode and sys.flags.dont_write_bytecode
    checks = HERE / 'POLICY_CONTROLLER_CHECKS_v2_c976354acd594b56a4f97c83dff78a48.json'
    receipt = json.loads(checks.read_text(encoding='utf-8'))
    assert receipt['passed'] and receipt['simulation_only']
    sources = {n: sha(HERE / n) for n in ['policy_controller.py', 'native_transport.py',
                                        'local_scalar_scorer.py', 'check_policy_controller.py']}
    assert sources == receipt['source_hashes']
    prior_review = HERE / 'ROOT_CONTROLLER_INTERFACE_REVIEW_v1.json'
    review = write('ROOT_CONTROLLER_INTERFACE_REVIEW_v2.json', {
        'schema': 'model_dream_root_controller_interface_review_v2',
        'prior_review': {'path': str(prior_review), 'sha256': sha(prior_review)},
        'first_discoveries_preserved': True,
        'findings': [
            {'by': 'root', 'problem': 'Transport pre-created worker output, conflicting with the worker absent-output contract',
             'repair': 'Worker uniquely creates output; launch metadata/logs/intent/driver use separate launches directory',
             'check': 'Real native launch source and real worker job validator; zero model updates'},
            {'by': 'root', 'problem': 'Truth accessor ran before all saved decoder/hash/state gates completed',
             'repair': 'Two-phase validation and metrics; all records and anchor validated before one truth accessor',
             'check': 'Early and late audit failure each truth_calls=0; no real metric labels read'},
            {'by': 'independent_static_reviewer', 'problem': 'Fork/exec identity window, unreadable identities and recovery authority',
             'repair': 'Bounded exact argv handshake; CHILD_CREATED preserves own PID before handshake; unknown alive never frees a slot; recovery records new current authority',
             'check': 'Real launch handshake fixture; mock unknown identity holds all slots; prior controller/recovery AccessDenied prevents new identity claim or launch'},
            {'by': 'root_and_independent_static_reviewer', 'problem': 'Recovery did not independently check live source/gates and step0 anchor was a path only',
             'repair': 'Recover rechecks live freeze before identity claim; private step0 bytes/array/queryIDs/result/checkpoint binding checked before metrics and on recovery',
             'check': 'Changed source/gate rejected before any claim; three anchor drift types truth_calls=0'},
            {'by': 'independent_static_reviewer', 'problem': 'Action identity/duplicate/prefix/resources could be rejected only after native launches',
             'repair': 'Pure prelaunch source/policy/state/queued prefix/target/unique chain/budget/slot gate before dispatch intent and Popen',
             'check': 'Six malformed action classes each launch_calls=0'}],
        'controller_source_hashes': sources, 'checks': {'path': str(checks), 'sha256': sha(checks)},
        'policy_decision_sha256': receipt['policy_decision_sha256'],
        'live_adoption': False, 'actual_research_GPU_dispatch': False})
    contract = write('CONTROLLER_RUNTIME_CONTRACT_v2.json', {
        'schema': 'model_dream_controller_runtime_contract_v2',
        'status': 'implemented_and_engineering_tested_pending_exact_new_source_gates',
        'controller_source_hashes': sources, 'checks': {'path': str(checks), 'sha256': sha(checks)},
        'root_interface_review': review,
        'policy_decision_sha256': receipt['policy_decision_sha256'],
        'worker_source_hash_keys': ['source/__init__.py', 'source/packet_contract.py', 'source/model.py',
                                    'source/engine.py', 'research_worker.py', 'cuda_contract_gate.py'],
        'protocol': {'minimum_segment': 6000, 'segment_targets': [6000, 12000, 20000],
                     'checkpoint_steps': [0, 500, 2000, 6000, 12000, 20000], 'threads_per_worker': 2, 'max_worker_cap': 8},
        'freeze_assembly_requirements': {
            'schema': 'future_freeze_v1', 'study_schema': 'model_dream_source_freeze_v1',
            'status': 'valid', 'research_authorized': True,
            'policy': 'Use unchanged policy_evolution_v1.dispatch_adapter.prepare_future_freeze; decision remains hash-bound',
            'source_maps': 'Include exact controller_source_hashes keys here and exact six worker_source_hashes keys',
            'initial_jobs': 'Each chain has job_path/local SHA, exact argv array, canonical argv SHA; only freeze SHA placeholder is expanded',
            'continuation_templates': 'Each chain locks target12k/20k static job plus canonical SHA and argv template SHA; resume binds previous terminal RESULT only',
            'capsules': 'Each own-inner scope binds private capsule manifest and packet SHA',
            'gates': 'root_review, engineering_cuda, deployment each path/SHA plus local_path when remote POSIX path differs; all passed; first two same exact worker_source_hashes',
            'root_review': 'live_research_launch_authorized=true only after root reviewed exact source',
            'worker_choice': 'engineering_evidence_sha256 equals CUDA gate SHA; measured_useful_throughput_choice=true; chosen_workers=max_workers<=8 based on useful throughput, never memory filling',
            'metric_isolation': 'Uploaded freeze has local_metric_bindings_sha256 only; METRIC_BINDINGS contains scoped local metric_only paths and stays local',
            'transport': 'Dedicated study POSIX remote_root/python/freeze; existing task remote.py SHA and existing key/knownhosts references, no private key read'},
        'consume_loop': [
            'Root reviews new exact source and deployment gates before launch; engineering fixture is separate from research',
            'Controller records own identity and immutable initial state; next_actions -> pure prelaunch validation -> native argv launch with exclusive launch directory and preserved child PID',
            'Actually launched receipts -> apply_admission_receipts -> exclusive input-state claim and immutable consumed state',
            'Only confirmed-ended managed child complete RESULT is consumed; unreadable/unknown identity holds its slot',
            'Each saved record gets remote fresh decoder with zero AdamW/backward and no truth, then local downloaded bytes/state/prediction/FIT/anchor checks',
            'All checkpoints and anchor passed -> local own-inner truth once -> finite scalar feedback receipt; labels/path/arrays never enter worker or policy',
            'completed_segment -> next_actions -> real continued worker resumes terminal full optimizer/RNG state, or stop preserves selected checkpoint, or branch writes model-agent source-edit request',
            'Invalid execution produces no model score, preserves evidence and admitted budget, no automatic retry or other-process kill'],
        'recovery': 'Explicit root authorization binds private snapshot SHA and exact immutable state path/SHA; prior controller confirmed absent; no pending dispatch intent; current live gates/anchors revalidated; record new authority without relaunching children',
        'partial_launch_failure': 'Fail closed with individual native launch events, CHILD_CREATED and uncommitted intent; root reconciliation required, no blind batch restart',
        'local_command_argv': [r'D:\python\python.exe', '-X', 'utf8', '-B', str(HERE/'policy_controller.py'),
            '--freeze', '<root-reviewed-new-FREEZE.json>', '--metric-bindings', '<local-METRIC_BINDINGS.json>',
            '--runtime', '<new-study-runtime-directory>', '--live'],
        'current_facts': {'implemented': True, 'engineering_checks_passed': True, 'historical_policy_selected': True,
            'new_research_freeze_adopted': False, 'real_research_GPU_dispatched': False,
            'actual_local_launch_fixture_updates': 0, 'mock_valid_segments': 12, 'mock_invalid_segments': 3,
            'CUDA_engineering_gate': 'Initial exact source gate failed in Mini deterministic median after 6 actual NCA engineering updates. Root authorized the one-line mathematical equivalent lower-quantile source repair and CPU proof passed. New private_capsules_v3 prepared; exact new-source CUDA/deployment gate not yet passed here. No research update.'},
        'scientific_limits': 'Historical related folds/policies are reused and adaptively selected; the policy is not an unbiased future-gain claim; step0 paired row SE is not independent training-noise calibration; source edit is autonomous research-agent work, not a regression-network self-update.'})
    engineering = HERE / 'ROOT_CONTROLLER_ENGINEERING_REVIEW_v1.json'
    delivery = write('CONTROLLER_DELIVERY_BINDINGS_v2.json', {
        'schema': 'model_dream_controller_delivery_bindings_v2',
        'controller_source_hashes': sources, 'checks': {'path': str(checks), 'sha256': sha(checks)},
        'checks_base': receipt['base_checks'], 'root_interface_review': review,
        'runtime_contract': contract, 'root_engineering_review_v1': {'path': str(engineering), 'sha256': sha(engineering)},
        'root_engineering_v2_check_SHA_acknowledgement_pending': True,
        'source_policy_decision_sha256': receipt['policy_decision_sha256'],
        'runtime_code_revised_after_root_review': False, 'only_check_script_supplemented': True,
        'adopted_into_new_research_freeze': False, 'actual_GPU_research_dispatched': False})
    print(json.dumps({'review': review, 'contract': contract, 'delivery': delivery}, ensure_ascii=False))

if __name__ == '__main__': main()

"""Bind owner engineering evidence and independently reread fixes, without rerun."""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import ast
import json
import sys

HERE = Path(__file__).resolve().parent
STUDY = Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003\model_dream_cycle_v1')
OUTPUT = HERE / 'independent_pipeline_static_review_v2'
BASE = STUDY / 'POLICY_CONTROLLER_CHECKS_202ea4eebca7440680b14017916328fa.json'
SUPPLEMENT = STUDY / 'POLICY_CONTROLLER_CHECKS_v2_c976354acd594b56a4f97c83dff78a48.json'
BASE_SHA = 'dff993b0dc28a1453d7ccacca52e4664eb09eebe33297105727eec3561c41c01'
SUPPLEMENT_SHA = '5b506367325f75b94dd528ede37b9857efc990ad4b9131ad5ab12cd008552073'

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

if sys.executable.lower() != r'D:\python\python.exe'.lower():
    raise ValueError('Dpython only')
if digest(BASE) != BASE_SHA or digest(SUPPLEMENT) != SUPPLEMENT_SHA:
    raise ValueError('Owner completed engineering receipts differ')
base, supplemental = read(BASE), read(SUPPLEMENT)
if not base['passed'] or not supplemental['passed'] or not supplemental['base_checks']['not_rerun']:
    raise ValueError('Completed engineering-only evidence required')
unknown = supplemental['unknown_recovery']
if set(unknown['rejections']) != {'prior_controller_AccessDenied', 'prior_recovery_claim_AccessDenied'} \
        or unknown['new_identity_claims'] != 0 or unknown['native_launch_calls'] != 0 \
        or unknown['authority_pointer_changed'] is not False:
    raise ValueError('Both required unknown recovery cases must reject without actions')
OUTPUT.mkdir(exist_ok=False)
sources = {}
for name, expected in supplemental['source_hashes'].items():
    raw = (STUDY / name).read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError('Reviewed engineering source has changed: ' + name)
    ast.parse(raw.decode('utf-8-sig'), filename=str(STUDY / name))
    (OUTPUT / name).write_bytes(raw)
    sources[name] = {'path': str(STUDY / name), 'sha256': expected,
                     'independent_snapshot': str(OUTPUT / name)}
failure = STUDY / 'cuda_engineering_receipts_v1' / 'CUDA_GATE_FAILED.json'
if digest(failure) != '8d145a6c22a19176bdd009778b557c74165127159f9eca44d6cf22cb15bcd7a7':
    raise ValueError('Preserved failed CUDA evidence differs')
report = {
    'schema': 'independent_pipeline_static_fix_recheck_v2',
    'timestamp_utc': datetime.now(timezone.utc).isoformat(),
    'reviewer': 'gpu_next_structure_scout',
    'review_status': 'identified_controller_scoring_identity_findings_addressed_in_read_source_and_owner_CPU_fixtures',
    'prior_static_review': {'path': str(HERE / 'independent_pipeline_static_review_v1' / 'INDEPENDENT_PIPELINE_STATIC_REVIEW.json'),
                            'sha256': '88ae9b17d4077bb001994e83ac1f38ce841ce120919dd36c71fffc7fb83f4db4',
                            'preserved': True},
    'source_bindings': sources,
    'owner_engineering_evidence': {
        'base': {'path': str(BASE), 'sha256': BASE_SHA},
        'supplement': {'path': str(SUPPLEMENT), 'sha256': SUPPLEMENT_SHA},
        'owner_executed': True, 'independent_reviewer_reran_fixtures': False,
        'real_zero_training_native_output_ownership_check': base['ownership'],
        'all_checkpoint_truth_order_negative_checks': base['truth_gate'],
        'prelaunch_and_source_recovery_negative_checks': base['prelaunch_and_recovery'],
        'unknown_identity_recovery_negative_checks': unknown,
        'unknown_child_identity_never_releases_slot_or_reads_feedback': base['unknown_child_identity_never_releases_slot_or_reads_feedback'],
        'immutable_state_recovery_from_actually_ended_local_child': base['immutable_state_recovery_from_actually_ended_local_child'],
        'managed_children_not_relaunched_on_recovery': base['managed_children_not_relaunched_on_recovery']
    },
    'independently_reread_final_fixes': [
        'Separate launcher metadata directory preserves worker output exclusive creation.',
        'CHILD_CREATED records the actual Popen child PID before bounded exact argv identity handshake.',
        'psutil NoSuchProcess is confirmed absent; other identity errors remain unknown and do not release worker slots or authorize recovery.',
        'Recovery begins with complete live freeze bytes/source sets/hash/gates verification; unique recovery claim owns current controller authority.',
        'Recovery checks the hash-bound step0 anchor before creating a new recovery claim.',
        'Pure prelaunch checks bind policy/source, distinct queued chains/start/target, unconsumed input, worker slots and update budget before Popen.',
        'All segment checkpoint decoder/hash/state/NPZ/array/FIT validations plus anchor integrity precede one local truth access.',
        'Initial anchor is bound by NPZ/array/query-ID hashes, chain/scope/freeze/source-result/checkpoint provenance.',
        'Partial multi-child dispatch failure retains immutable per-child events and FAILED.children; pending intent blocks blind automatic recovery.'
    ],
    'engineering_and_scientific_limits': {
        'owner_CPU_receipts_are_not_saved_research_decoder_or_GPU_quality_evidence': True,
        'order_fixture_saved_state_and_GPU_decoder_stubbed': True,
        'independent_reviewer_read_source_and_receipts_not_execute_models': True,
        'no_real_truth_file_read_by_reviewer_or_engineering_fixture': True,
        'no_new_research_updates_or_scores': True,
        'CUDA_engineering_v1': {'failure_path': str(failure), 'failure_sha256': digest(failure),
                                'passed': False, 'actual_engineering_updates': 6,
                                'actual_engineering_backward_calls': 6, 'actual_research_updates': 0,
                                'cause': 'CUDA median with indices unsupported under strict deterministic algorithms',
                                'failure_is_model_negative': False, 'preserved': True},
        'new_model_source_repair_requires_independent_root_admission_and_actual_new_CUDA_gate': True,
        'final_worker_capsule_freeze_not_established_by_this_review': True,
        'research_launch_authorized_by_this_review': False,
        'promotion_or_official_gain_claimed': False,
        'no_test_list_or_research_protocol_expansion': True
    },
    'closed_SAM_remains': {'root_closure_sha256': 'd1702be7f65ab9651d641fe5a5e1090ca203482ed9a390a0f77229377449db2e',
                           'pair_updates': 2000, 'SAM_updates': 1000, 'rho0_reused_updates': 1000,
                           'saved_audits': 6, 'current_updates': 0,
                           'stop': True, 'extension_authorized': False,
                           'initial_guard_failure_cause_unknown_preserved': True}
}
path = OUTPUT / 'INDEPENDENT_PIPELINE_STATIC_FIX_RECHECK.json'
with path.open('x', encoding='utf-8', newline='\n') as stream:
    json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    stream.write('\n')
print(json.dumps({'report': str(path), 'sha256': digest(path)}, ensure_ascii=False))

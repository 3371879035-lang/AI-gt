"""Root approval and a single bounded privileged-supervision paired pilot."""
from pathlib import Path
import sys, ast, json
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runner import read, put, sha, now
from approve_recovery_and_local_rfm import start

S = ROOT / 'model_dream/after_forest_cascade_feedback'
H = S / 'actual_engineering/run.py'
assert sha(S / 'main.py') == '605eeac392cb55ef4c8273d7494698dffece1405bbed7c0f9b9f6d52441ce0e9'
assert sha(H) == 'aeff48ed89221ebce4982870d4a0d22f95eff6128ae8b24b57eecd106152c926'
manifest = read(S / 'MANIFEST.json')
assert all(sha(S / n) == h for n, h in manifest['files'].items())
plan = read(S / 'PROPOSAL.json')
assert all(sha(ROOT / n) == h for n, h in plan['input_bindings'].items())
history = read(S / 'HISTORY_BINDING_AGGREGATE.json')
assert all(sha(Path(r['path'])) == r['sha256'] for r in history['records'])
independent_path = ROOT / 'reviews/PRIVILEGED_DISTILLATION_INDEPENDENT_SOURCE_REVIEW.json'
independent = read(independent_path)
assert independent['status'] == 'INDEPENDENT_SOURCE_REVIEW_NO_BLOCKERS'
assert independent['blocker_count'] == 0
assert all(sha(S / n) == h for n, h in independent['inspected_sha256'].items())
assert all(sha(ROOT / n) == h for n, h in independent['supporting_source_sha256'].items())
synthetic = read(S / 'SYNTHETIC_REPORT.json')
assert synthetic['status'] == 'SYNTHETIC_ONLY_PASS'
assert synthetic['contract_groups'] == 8
files = ('main.py', 'test_synthetic.py', 'MODEL_DECISION.md', 'PROTOCOL.md',
         'SYNTHETIC_REPORT.json', 'PROPOSAL.json', 'PRIMARY_SOURCE_RECEIPT.json',
         'HISTORY_BINDING_AGGREGATE.json', 'actual_engineering/run.py',
         'actual_engineering/SOURCE_PLAN.md')
for n in files:
    if n.endswith('.py'):
        ast.parse((S / n).read_text('utf-8'))
gate = ROOT / 'reviews/PRIVILEGED_DISTILLATION_SOURCE_ROOT_REVIEW.json'
put(gate, dict(
    status='ROOT_SOURCE_APPROVED_FOR_ONE_PAIRED_INTERNAL_ENGINEERING', time=now(),
    engineering_helper_sha256=sha(H), proposal_sha256=sha(S / 'PROPOSAL.json'),
    source_files={n: sha(S / n) for n in files},
    independent_source_review_sha256=sha(independent_path),
    verified_history_bindings=len(history['records']),
    root_read_complete_main_tests_protocol_history_and_actual_helper=True,
    actual_training_authorized=True, formal_training_authorized=False,
    approved_scope='One fixed dev0 paired zero-privilege versus observed-fit-Iron teacher distillation; original internal selection and own-fit refit; outer targets remain NaN',
    maximum_worker_fits=4, maximum_native_fits=16, maximum_boost_stages=1280,
    teacher_held_Time_excluded_from_teacher_training=True,
    privileged_Iron_only_within_current_fit=True, student_serves_raw_X_only=True,
    exact_control='Same three teacher folds, student graph, hard/soft L1 weights and native budget; privileged teacher column zero versus observed fit-Iron',
    learned_full_selection_student_and_selected_refit_cold_checks_required=True,
    native_threads=1, preimport_gib=5.9, memory_reserve_gib=5,
    allowed_total_machine_used_core_cap=20, max_arm_workers=2,
    resource_scope='Sampled admission and stage/fit callbacks, not an OS global lock or continuous interruption of synchronous native fits',
    known_risks=['Privileged Iron realization may be unpredictable from X',
                 'Teacher bias and two-label L1 flat intervals',
                 'Tree student function may remain weaker than W07'],
    proposal_helper_status_overlay='The frozen proposal carries stale source-era helper status; this later root gate approves the finalized hash-bound helper',
    primary_source='https://github.com/lopezpaz/distillation_privileged_information',
    full_paper_reproduction=False, external_data_weights_used=False,
    outer_scored=False, candidate=False, benefit_established=False))
print(json.dumps(start('privileged_distillation', H, gate, H.parent / 'START.json'), ensure_ascii=False))

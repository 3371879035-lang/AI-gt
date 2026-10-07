"""Snapshot only reviewed engineering source; no imports, runtime or model work."""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import ast
import json
import sys

HERE = Path(__file__).resolve().parent
STUDY = Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003\model_dream_cycle_v1')
OUTPUT = HERE / 'independent_pipeline_static_review_v1'
if sys.executable.lower() != r'D:\python\python.exe'.lower():
    raise ValueError('Existing Dpython only')
OUTPUT.mkdir(exist_ok=False)
sources = {}
for name in ('policy_controller.py', 'native_transport.py', 'local_scalar_scorer.py'):
    path = STUDY / name
    raw = path.read_bytes()
    ast.parse(raw.decode('utf-8-sig'), filename=str(path))
    (OUTPUT / name).write_bytes(raw)
    sources[name] = {'absolute_source_path': str(path), 'snapshot_sha256': sha256(raw).hexdigest(),
                     'private_snapshot_path': str(OUTPUT / name), 'AST_parse': True}

report = {
    'schema': 'independent_engineering_pipeline_static_review_v1',
    'timestamp_utc': datetime.now(timezone.utc).isoformat(),
    'reviewer': 'gpu_next_structure_scout', 'controller_owner': 'model_led_policy_evolution',
    'study': str(STUDY), 'source_status': 'owner_engineering_mutable_not_final_freeze',
    'review_method': 'Read exact three source files plus directly called policy contracts and worker saved-decoder/restore guards.',
    'source_snapshots': sources,
    'no_reviewed_source_edited': True, 'no_training_or_remote_audit_executed': True,
    'no_query_truth_or_prediction_rows_read': True,
    'no_live_launch_authorization_from_this_static_review': True,
    'findings': [
        {'id': 'F01', 'priority': 1, 'topic': 'Output ownership',
         'origin': 'Root identified launcher mkdir versus worker require(not output.exists()) conflict.',
         'observed_fix': 'Launcher now creates independent launches metadata directory; worker exclusively creates result output.',
         'status': 'Source fix observed; owner required engineering execution receipt.'},
        {'id': 'F02', 'priority': 1, 'topic': 'Scoring order and saved-array binding',
         'observed_fix': 'All recorded saved decoder, byte/hash, state, NPZ schema/finite/positive, array identity and FIT diagnostic checks precede the single local _truth call.',
         'status': 'Source fix observed; owner first/late failure fixtures must show zero truth calls.'},
        {'id': 'F03', 'priority': 1, 'topic': 'Actual child identity and unknown status',
         'original_defect': 'Immediate psutil cmdline capture can catch fork/exec launcher argv; treating every psutil.Error as absent can release a still occupied slot.',
         'observed_fix': 'Bounded exact argv handshake and unknown status seen in native source. Recovery still needed the same absent versus unknown distinction at earlier review.',
         'required_failure_evidence': 'Persist immediately created own child PID in exclusive launch metadata before handshake, so unresolved handshake still leaves an identifiable own process and no blind retry.',
         'status': 'Owner integrating narrow identity fixes; final hashes and engineering receipts pending.'},
        {'id': 'F04', 'priority': 1, 'topic': 'Recovery source guards and current authority',
         'original_defect': 'Recovery called validate_live_binding but bypassed initialize-only _verify_live_freeze, so actual source and root/CUDA/deployment gates were not revalidated.',
         'observed_fix': 'Unique hash-bound recovery claim with current process identity and separate controller authority pointer observed.',
         'required_remaining_source_check': 'At recovery entry, full live source/gate verification and fail-closed old-controller identity checks must run before any native action.',
         'status': 'Owner acknowledged and implementing; static review is not proof of runtime pass.'},
        {'id': 'F05', 'priority': 2, 'topic': 'Continuation anchor integrity',
         'original_defect': 'Only anchor_path was retained; continued paired-row contribution SE could read changed step0 prediction bytes.',
         'required_binding': 'Retain anchor NPZ hash, array hash, IDs/provenance and shape/finite/positive checks before touching truth; preserve binding on recovery.',
         'status': 'Root and independent reviewer found same issue; owner combining fix.'},
        {'id': 'F06', 'priority': 1, 'topic': 'Admission guards before actual launch',
         'original_defect': 'consume initially checked scheduler input SHA; source/policy/duplicate/resource assertions ran mainly in apply_admission_receipts after native launch.',
         'required_guard': 'Validate source/policy binding, distinct queued chains/start/target, available slots and remaining update reservation before launching any child; keep real acknowledgement checks afterward.',
         'status': 'Reported to owner; no duplicated simulation executed by reviewer.'}
    ],
    'reviewed_non_defects_and_limits': [
        'reserved_updates is conservative cumulative admitted budget; keeping invalid admitted credit reserved does not cause overspend and was not reported as a leak.',
        'Partial multi-child launch interruption preserves immutable per-child event and controller FAILED.children; uncommitted dispatch intent explicitly blocks automatic recovery. Root must reconcile actual own identities individually; never relaunch blindly.',
        'Saved fresh decoder compares decoded arrays to the actual NPZ and restores complete training projection/preprocessing/source/config/init/job binding; local scorer not repeating those fields is covered by the independent source decoder.',
        'Full source restore checks complete trace length, optimizer age and CPU/CUDA RNG. This static review does not replace the real GPU gate or scientific saved-state audit.',
        'paired_se currently describes row contribution variation relative to step0 anchor; it is not calibrated independent training noise. Current retained-frontier policy explicitly does not claim significant drawdown or convergence.',
        'Recovery authorization is explicitly root reviewed and hash-bound. Arbitrary rollback must not be inferred as supported; pending intent requires reconciliation.'
    ],
    'sam_closed_authority': {
        'path': str(HERE / 'ROOT_FIXED_PAIRED_SAM_REVIEW.json'),
        'sha256': 'd1702be7f65ab9651d641fe5a5e1090ca203482ed9a390a0f77229377449db2e',
        'completed_pair_updates': 2000, 'saved_audits': 6, 'stop': True,
        'no_extension_or_parameter_rescue': True, 'current_training': False,
        'initial_zero_update_FIT_guard_failure_cause': 'unknown_preserved'
    },
    'metadata_corrected': {
        'actual_completed_controller_pid': 41884, 'historical_original_pid': 41003,
        'readonly_current_check_script': str(HERE / 'check_root_closed_sam_phase.py'),
        'old_STATE_FREEZE_sources_preserved': True,
        'new_pipeline_status': 'engineering_only_final_freeze_and_launch_not_claimed'
    }
}
path = OUTPUT / 'INDEPENDENT_PIPELINE_STATIC_REVIEW.json'
with path.open('x', encoding='utf-8', newline='\n') as stream:
    json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    stream.write('\n')
print(json.dumps({'report': str(path), 'sha256': sha256(path.read_bytes()).hexdigest(),
                  'source_hashes': {name: item['snapshot_sha256'] for name, item in sources.items()}}, ensure_ascii=False))

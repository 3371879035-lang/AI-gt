"""Mutable supervision: preserve SAM closure and distinguish engineering failure."""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
TASK = Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
STUDY = TASK / 'model_dream_cycle_v1'
FAILURE = STUDY / 'cuda_engineering_receipts_v1' / 'CUDA_GATE_FAILED.json'
EXPECTED_FAILURE = '8d145a6c22a19176bdd009778b557c74165127159f9eca44d6cf22cb15bcd7a7'
ROOT_CLOSURE = 'd1702be7f65ab9651d641fe5a5e1090ca203482ed9a390a0f77229377449db2e'

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def write_new(path, data):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')

if sys.executable.lower() != r'D:\python\python.exe'.lower():
    raise ValueError('Dpython only')
if digest(FAILURE) != EXPECTED_FAILURE or digest(HERE / 'ROOT_FIXED_PAIRED_SAM_REVIEW.json') != ROOT_CLOSURE:
    raise ValueError('Actual failure or closed SAM authority changed')
failure = read(FAILURE)
if failure['passed'] is not False or failure['AdamW_updates'] != 6 or failure['backward_calls'] != 6 or failure['research_updates'] != 0:
    raise ValueError('Exact observed engineering execution counts required')
preserved = [HERE / 'STATE.json', HERE.parent / 'cold_sam_v1' / 'STATE.json',
             HERE.parent / 'cold_sam_v1' / 'FREEZE.json', FAILURE]
before = {str(path): digest(path) for path in preserved}
timestamp = datetime.now(timezone.utc).isoformat()
for name in ('CURRENT_STATE.json', 'SETTINGS.json'):
    path = TASK / name
    value = read(path)
    if value['active_phase'] != 'cold_sam_f0_v1' or not value['active_phase_status'].startswith('root_closed_rejected_fixed_protocol'):
        raise ValueError('Another research phase has started; do not overwrite metadata')
    write_new(HERE / ('PRE_NEXT_ENGINEERING_FAILED_' + name), value)
    value.update(next_phase_status='independent_model_dream_cycle_v1_engineering_compatibility_repair',
                 next_pipeline_engineering_in_progress=True,
                 next_pipeline_status='CUDA_engineering_v1_failed_compatibility_not_model_negative',
                 next_pipeline_CUDA_engineering_passed=False,
                 next_pipeline_engineering_failure_authority=str(FAILURE),
                 next_pipeline_engineering_failure_sha256=EXPECTED_FAILURE,
                 next_pipeline_engineering_execution_receipt=str(STUDY / 'CUDA_ENGINEERING_REMOTE_EXECUTION_v1.json'),
                 next_pipeline_engineering_actual_AdamW_updates=6,
                 next_pipeline_engineering_actual_backward_calls=6,
                 next_pipeline_actual_research_updates=0,
                 next_pipeline_GPU_research_training_active=False,
                 next_pipeline_GPU_training_active=False,
                 next_pipeline_research_launch_claimed=False,
                 next_pipeline_engineering_failure_is_model_negative=False,
                 next_pipeline_failed_gate_preserved=True,
                 next_pipeline_automatic_retry_authorized=False,
                 next_pipeline_new_source_capsule_requires_independent_root_admission=True,
                 next_phase_GPU_research_running_claimed=False,
                 GPU_research_training_currently_active=False,
                 next_pipeline_failure_metadata_updated_at_utc=timestamp)
    pending = path.with_name(path.name + '.engineering_failure_pending')
    write_new(pending, value)
    pending.replace(path)
supervisor = TASK / 'SUPERVISOR.txt'
old = supervisor.read_text(encoding='utf-8')
(HERE / 'PRE_NEXT_ENGINEERING_FAILED_SUPERVISOR.txt').write_text(old, encoding='utf-8')
header = (f'NEXT PIPELINE ENGINEERING COMPATIBILITY FAILURE ({timestamp}):\n'
          f'Actual receipt: {FAILURE}\n'
          f'SHA256: {EXPECTED_FAILURE}\n'
          'CUDA v1 performed 6 engineering AdamW updates / 6 backward calls.\n'
          'Mini failed during initializer before its first update; research updates are 0.\n'
          'Cause: CUDA median with indices is unsupported under strict deterministic algorithms.\n'
          'This is compatibility failure, not model quality evidence. The old failed gate is preserved.\n'
          'No automatic retry or research launch; a repaired source/capsule needs separate root admission.\n'
          'SAM stays rootclosed/rejected at pair2000 updates and six saved audits; no extension.\n\n')
supervisor.write_text(header + old, encoding='utf-8')
after = {str(path): digest(path) for path in preserved}
if before != after:
    raise ValueError('Frozen SAM or engineering failure evidence changed')
write_new(HERE / 'NEXT_PIPELINE_ENGINEERING_COMPATIBILITY_FAILURE_METADATA_RECEIPT.json', {
    'timestamp_utc': timestamp, 'root_closed_SAM_sha256': ROOT_CLOSURE,
    'engineering_failure_sha256': EXPECTED_FAILURE,
    'engineering_updates': 6, 'engineering_backward_calls': 6, 'next_pipeline_research_updates': 0,
    'research_training_claimed': False, 'no_automatic_retry': True,
    'metadata_hashes': {name: digest(TASK / name) for name in
                        ('CURRENT_STATE.json', 'SETTINGS.json', 'SUPERVISOR.txt')},
    'preserved_evidence_before': before, 'preserved_evidence_after': after,
    'no_query_truth_or_model_work': True})
print('Closed SAM unchanged; next phase compatibility repair, engineering6/research0, no retry/launch.')

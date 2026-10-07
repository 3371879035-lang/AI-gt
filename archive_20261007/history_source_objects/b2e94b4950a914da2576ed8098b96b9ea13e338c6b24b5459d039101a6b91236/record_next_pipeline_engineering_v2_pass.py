"""Mutable metadata only: actual CUDA v2 pass, research launch still absent."""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
TASK = Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
STUDY = TASK / 'model_dream_cycle_v1'
GATE = STUDY / 'cuda_engineering_receipts_v2' / 'CUDA_GATE.json'
GATE_SHA = '3d8d2f8c080cb649bbf9a56005f40d8ce9be865a94e19c2f6c78eeab1d8673cf'
FAILED_V1 = STUDY / 'cuda_engineering_receipts_v1' / 'CUDA_GATE_FAILED.json'
FAILED_V1_SHA = '8d145a6c22a19176bdd009778b557c74165127159f9eca44d6cf22cb15bcd7a7'
CLOSURE_SHA = 'd1702be7f65ab9651d641fe5a5e1090ca203482ed9a390a0f77229377449db2e'
REMOTE_GATE_ROOT = '/home/ubuntu/ai_gt_gpu_20261003/model_dream_cycle_v2/engineering_cuda_v2'

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def write_new(path, data):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')

if sys.executable.lower() != r'D:\python\python.exe'.lower() or not sys.flags.utf8_mode or not sys.flags.dont_write_bytecode:
    raise ValueError('Existing Dpython -X utf8 -B only')
if digest(GATE) != GATE_SHA or digest(FAILED_V1) != FAILED_V1_SHA \
        or digest(HERE / 'ROOT_FIXED_PAIRED_SAM_REVIEW.json') != CLOSURE_SHA:
    raise ValueError('Actual CUDA gates or root SAM closure bytes changed')
gate, old_failure = read(GATE), read(FAILED_V1)
if gate['passed'] is not True or gate['actual_engineering_AdamW_updates'] != 9 \
        or gate['actual_backward_calls'] != 9 or gate['research_updates'] != 0 \
        or gate['query_truth_read'] is not False:
    raise ValueError('Actual v2 nine-update engineering-only pass required')
if old_failure['AdamW_updates'] != 6 or old_failure['backward_calls'] != 6 or old_failure['research_updates'] != 0:
    raise ValueError('Preserve actual old v1 six-update engineering failure accounting')
if {record['method'] for record in gate['methods']} != {'nca_full', 'nca_sns50', 'tabm_mini_deepen'} \
        or not all(record['continuous_resume_byteexact'] and record['query_decoder_permutation_and_8singleton_passed']
                   for record in gate['methods']):
    raise ValueError('Actual three-method engineering evidence incomplete')
for name, expected in gate['worker_source_hashes'].items():
    if digest(STUDY / name) != expected:
        raise ValueError('Current source differs from actual v2 gate: ' + name)
preserved = [HERE / 'STATE.json', HERE.parent / 'cold_sam_v1' / 'STATE.json',
             HERE.parent / 'cold_sam_v1' / 'FREEZE.json', FAILED_V1, GATE]
before = {str(path): digest(path) for path in preserved}
timestamp = datetime.now(timezone.utc).isoformat()
for name in ('CURRENT_STATE.json', 'SETTINGS.json'):
    path = TASK / name
    value = read(path)
    if value['active_phase'] != 'cold_sam_f0_v1' or not value['active_phase_status'].startswith('root_closed_rejected_fixed_protocol'):
        raise ValueError('A research phase was launched; do not overwrite its metadata')
    write_new(HERE / ('PRE_NEXT_ENGINEERING_V2_PASSED_' + name), value)
    value.update(next_phase_status='engineering_passed_preparing_root_freeze',
                 next_pipeline_status='CUDA_engineering_v2_passed_preparing_root_freeze',
                 next_pipeline_engineering_in_progress=False,
                 next_pipeline_root_final_source_review_in_progress=True,
                 next_pipeline_root_freeze_pending=True,
                 next_pipeline_CUDA_engineering_passed=True,
                 next_pipeline_CUDA_engineering_authority=str(GATE),
                 next_pipeline_CUDA_engineering_sha256=GATE_SHA,
                 next_pipeline_CUDA_engineering_remote_directory=REMOTE_GATE_ROOT,
                 next_pipeline_gate_worker_source_hashes=gate['worker_source_hashes'],
                 next_pipeline_engineering_actual_AdamW_updates=9,
                 next_pipeline_engineering_actual_backward_calls=9,
                 next_pipeline_actual_research_updates=0,
                 next_pipeline_engineering_current_alias_scope='Actual passed v2 gate only:9 engineering updates; failed v1 remains separate6',
                 next_pipeline_engineering_prior_v1_actual_updates=6,
                 next_pipeline_engineering_prior_v1_actual_backward_calls=6,
                 next_pipeline_engineering_prior_v1_failure_authority=str(FAILED_V1),
                 next_pipeline_engineering_prior_v1_failure_sha256=FAILED_V1_SHA,
                 next_pipeline_failed_gate_preserved=True,
                 next_pipeline_engineering_failure_is_model_negative=False,
                 next_pipeline_GPU_research_training_active=False,
                 next_pipeline_GPU_training_active=False,
                 next_pipeline_live_policy_adoption_claimed=False,
                 next_pipeline_policy_live_adoption=False,
                 next_pipeline_research_launch_claimed=False,
                 next_pipeline_planned_worker_cap=8,
                 next_pipeline_planned_threads_per_worker=2,
                 next_pipeline_planned_fixed_chain_count=9,
                 next_pipeline_planned_queue_is_not_actual_training=True,
                 next_pipeline_automatic_retry_authorized=False,
                 next_phase_GPU_research_running_claimed=False,
                 GPU_research_training_currently_active=False,
                 GPU_port_is_implemented_and_training=False,
                 next_pipeline_engineering_throughput_is_short_sample=True,
                 next_pipeline_engineering_v2_metadata_updated_at_utc=timestamp)
    pending = path.with_name(path.name + '.engineering_v2_pass_pending')
    write_new(pending, value)
    pending.replace(path)
supervisor = TASK / 'SUPERVISOR.txt'
old = supervisor.read_text(encoding='utf-8')
(HERE / 'PRE_NEXT_ENGINEERING_V2_PASSED_SUPERVISOR.txt').write_text(old, encoding='utf-8')
header = (f'NEXT PIPELINE CUDA ENGINEERING V2 PASS ({timestamp}):\n'
          f'Actual receipt: {GATE}\n'
          f'SHA256: {GATE_SHA}\n'
          f'Actual remote engineering directory: {REMOTE_GATE_ROOT}\n'
          'V2 passed once with 9 engineering AdamW updates / 9 backward calls; research updates are 0.\n'
          'All three methods passed continuous optimizer/RNG resume and query permutation/singleton checks.\n'
          'This is engineering_passed_preparing_root_freeze, not training or live policy adoption.\n'
          'Root final source review and new freeze are pending. Planned cap8 / threads2 / fixed9 chains\n'
          'are preparation, not a running worker count or actual research queue.\n'
          'V1 failure remains immutable and separately counted as 6 engineering updates / research0.\n'
          'The closed SAM pair remains 2000 actual updates / six saved audits, stopped without extension.\n'
          'Do not switch active phase until the real new launch identity and state are supplied.\n\n')
supervisor.write_text(header + old, encoding='utf-8')
after = {str(path): digest(path) for path in preserved}
if before != after:
    raise ValueError('Preserved SAM/gate evidence changed')
receipt = HERE / 'NEXT_PIPELINE_ENGINEERING_V2_PASS_METADATA_RECEIPT.json'
write_new(receipt, {'timestamp_utc': timestamp, 'root_closed_SAM_sha256': CLOSURE_SHA,
                    'v2_actual_gate': str(GATE), 'v2_gate_sha256': GATE_SHA,
                    'v2_engineering_updates': 9, 'v2_engineering_backward_calls': 9,
                    'v1_preserved_failure_sha256': FAILED_V1_SHA, 'v1_engineering_updates': 6,
                    'research_updates': 0, 'research_training_or_live_adoption_claimed': False,
                    'active_phase_unchanged': 'cold_sam_f0_v1_rootclosed',
                    'next_phase_status': 'engineering_passed_preparing_root_freeze',
                    'metadata_hashes': {name: digest(TASK / name) for name in
                                        ('CURRENT_STATE.json', 'SETTINGS.json', 'SUPERVISOR.txt')},
                    'preserved_evidence_before': before, 'preserved_evidence_after': after,
                    'only_metadata_written_no_training_score_or_saved_audit': True})
print(json.dumps({'receipt': str(receipt), 'sha256': digest(receipt), 'research_updates': 0,
                  'next_phase_status': 'engineering_passed_preparing_root_freeze'}, ensure_ascii=False))

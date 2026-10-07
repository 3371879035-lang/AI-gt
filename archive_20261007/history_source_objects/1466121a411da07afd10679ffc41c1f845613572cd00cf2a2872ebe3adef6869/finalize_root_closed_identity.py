"""Correct mutable task pointers only; preserve every frozen SAM evidence file."""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
TASK = Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
EXPECTED = 'd1702be7f65ab9651d641fe5a5e1090ca203482ed9a390a0f77229377449db2e'

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def write_new(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')

def replace_json(path, value):
    pending = path.with_name(path.name + '.identity_update_pending')
    write_new(pending, value)
    pending.replace(path)

if sys.executable.lower() != r'D:\python\python.exe'.lower():
    raise ValueError('Use existing authorized Dpython only')
closure = HERE / 'ROOT_FIXED_PAIRED_SAM_REVIEW.json'
if digest(closure) != EXPECTED:
    raise ValueError('Root closure changed')
launch = HERE / 'RECOVERY_LAUNCH.json'
current = read(TASK / 'CURRENT_STATE.json')
settings = read(TASK / 'SETTINGS.json')
if current['active_phase'] != 'cold_sam_f0_v1' or settings['active_phase'] != 'cold_sam_f0_v1':
    raise ValueError('A new phase is current; do not overwrite it')
identity = current['real_own_controller_identity']
if identity['pid'] != 41884 or identity['start_time_ticks'] != 1819490:
    raise ValueError('Expected actual monitored recovery identity is absent')
if current['status_authority_sha256'] != EXPECTED or current['active_phase_root_scientific_review_pending']:
    raise ValueError('Root closed scientific authority required')
preserved = [HERE / 'STATE.json', HERE.parent / 'cold_sam_v1' / 'STATE.json',
             HERE.parent / 'cold_sam_v1' / 'FREEZE.json']
before = {str(path): digest(path) for path in preserved}
write_new(HERE / 'PRE_FINAL_IDENTITY_CURRENT_STATE.json', current)
write_new(HERE / 'PRE_FINAL_IDENTITY_SETTINGS.json', settings)
settings['historical_original_pair_controller_identity'] = settings['active_phase_own_controller_identity']
settings['active_phase_own_controller_identity'] = identity
settings['active_phase_own_controller_identity_authority'] = current['real_own_controller_identity_authority']
current['historical_original_pair_launch_receipt'] = current['active_phase_launch_receipt']
current['active_phase_launch_receipt'] = str(launch)
current['active_phase_launch_receipt_sha256'] = digest(launch)
settings['active_phase_launch_receipt'] = str(launch)
settings['active_phase_launch_receipt_sha256'] = digest(launch)
current['next_phase_implementation_authority'] = str(TASK / 'model_dream_cycle_v1')
settings['next_phase_implementation_authority'] = current['next_phase_implementation_authority']
timestamp = datetime.now(timezone.utc).isoformat()
current['final_identity_metadata_corrected_at_utc'] = timestamp
settings['final_identity_metadata_corrected_at_utc'] = timestamp
replace_json(TASK / 'CURRENT_STATE.json', current)
replace_json(TASK / 'SETTINGS.json', settings)
supervisor = TASK / 'SUPERVISOR.txt'
old = supervisor.read_text(encoding='utf-8')
with (HERE / 'PRE_FINAL_IDENTITY_SUPERVISOR.txt').open('x', encoding='utf-8', newline='\n') as stream:
    stream.write(old)
prefix = (f'CURRENT CONTROLLER IDENTITY CORRECTION ({timestamp}):\n'
          'The completed monitored recovery controller is PID 41884 / start ticks 1819490.\n'
          'PID 41003 is the preserved historical original pair controller, not current identity.\n'
          f'Actual recovery launch: {launch}\n'
          f'Root-closed authority SHA256: {EXPECTED}\n'
          'No controller is being restarted and no model/optimizer/audit work is performed.\n'
          'The next independent model_dream_cycle_v1 remains engineering only.\n\n')
supervisor.write_text(prefix + old, encoding='utf-8')
after = {str(path): digest(path) for path in preserved}
if before != after:
    raise ValueError('Preserved STATE/FREEZE changed')
write_new(HERE / 'FINAL_ROOT_CLOSED_IDENTITY_METADATA_RECEIPT.json', {
    'schema': 'mutable_task_root_closed_identity_correction_v1',
    'timestamp_utc': timestamp, 'root_closure_sha256': EXPECTED,
    'current_completed_controller_pid': 41884, 'current_worker_count': 0,
    'completed_pair_actual_updates': 2000, 'completed_SAM_updates': 1000,
    'reused_rho0_updates': 1000, 'current_training': False,
    'launch_receipt_sha256': digest(launch),
    'metadata_hashes': {name: digest(TASK / name) for name in
                        ('CURRENT_STATE.json', 'SETTINGS.json', 'SUPERVISOR.txt')},
    'preserved_STATE_FREEZE_before': before, 'preserved_STATE_FREEZE_after': after,
    'no_query_truth_read': True, 'no_optimizer_or_decoder_work': True,
    'next_pipeline_engineering_only': True})
print('Mutable CURRENT/SETTINGS/SUPERVISOR identity corrected to completed 41884; frozen evidence unchanged.')

"""Point mutable supervision at the nonmutating observer after root closure."""
from pathlib import Path
from hashlib import sha256
import ast
import json
import sys

HERE = Path(__file__).resolve().parent
TASK = Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
OBSERVER = HERE / 'check_root_closed_sam_phase.py'
EXPECTED = 'd1702be7f65ab9651d641fe5a5e1090ca203482ed9a390a0f77229377449db2e'

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

if sys.executable.lower() != r'D:\python\python.exe'.lower():
    raise ValueError('Dpython only')
ast.parse(OBSERVER.read_text(encoding='utf-8'), filename=str(OBSERVER))
if digest(HERE / 'ROOT_FIXED_PAIRED_SAM_REVIEW.json') != EXPECTED:
    raise ValueError('Root closure changed')
preserved = [HERE / 'STATE.json', HERE.parent / 'cold_sam_v1' / 'STATE.json',
             HERE.parent / 'cold_sam_v1' / 'FREEZE.json']
before = {str(path): digest(path) for path in preserved}
old_metadata = {}
for name in ('CURRENT_STATE.json', 'SETTINGS.json'):
    path = TASK / name
    value = json.loads(path.read_text(encoding='utf-8'))
    if value['active_phase'] != 'cold_sam_f0_v1' or value['active_phase_status'] != 'root_closed_rejected_fixed_protocol_waiting_new_pipeline_engineering':
        raise ValueError('Another phase is active or root closure authority absent')
    old_metadata[name] = {'sha256': digest(path), 'prior_check_script': value['active_phase_check_script']}
    value['historical_recovery_progress_check_script'] = value['active_phase_check_script']
    value['active_phase_check_script'] = str(OBSERVER)
    value['active_phase_check_script_sha256'] = digest(OBSERVER)
    value['active_phase_observer_is_readonly_root_closed'] = True
    pending = path.with_name(path.name + '.closed_observer_pending')
    with pending.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    pending.replace(path)
supervisor = TASK / 'SUPERVISOR.txt'
supervisor.write_text('ROOT-CLOSED READ-ONLY OBSERVER: ' + str(OBSERVER) + '\n'
                      'Do not run the preserved historical progress updater after closure.\n\n'
                      + supervisor.read_text(encoding='utf-8'), encoding='utf-8')
after = {str(path): digest(path) for path in preserved}
if before != after:
    raise ValueError('Preserved STATE/FREEZE changed')
with (HERE / 'ROOT_CLOSED_READONLY_OBSERVER_POINTER_RECEIPT.json').open('x', encoding='utf-8', newline='\n') as stream:
    json.dump({'root_closure_sha256': EXPECTED, 'observer': str(OBSERVER),
               'observer_sha256': digest(OBSERVER), 'AST_parse_only_no_observer_execution': True,
               'prior_metadata': old_metadata, 'metadata_hashes': {name: digest(TASK / name) for name in
                   ('CURRENT_STATE.json', 'SETTINGS.json', 'SUPERVISOR.txt')},
               'preserved_STATE_FREEZE_before': before, 'preserved_STATE_FREEZE_after': after,
               'no_model_work_or_query_truth_read': True}, stream, ensure_ascii=False, indent=2)
    stream.write('\n')
print('Closed-phase supervision now uses new read-only observer; old updater/evidence preserved.')

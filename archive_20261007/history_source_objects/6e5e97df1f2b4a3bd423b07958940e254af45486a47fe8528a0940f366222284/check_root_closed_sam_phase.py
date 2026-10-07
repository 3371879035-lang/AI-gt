"""Read existing root closure and this completed controller identity only.

This observer never writes CURRENT, SETTINGS, STATE or frozen evidence, never
decodes a model, and never starts/restarts a process or opens query labels.
"""
from hashlib import sha256
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
TASK = Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
ROOT_CLOSURE_SHA = 'd1702be7f65ab9651d641fe5a5e1090ca203482ed9a390a0f77229377449db2e'
REMOTE_RESULT_SHA = 'f658e3d7bdd87b0526169183cdc23cf26c69e297719336c15b63f4ff93affde0'
REMOTE_ROOT = '/home/ubuntu/ai_gt_gpu_20261003/cold_sam_f0_v1/sam_recovery_monitored_v1'
REMOTE_PYTHON = '/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python'

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def main():
    if sys.executable.lower() != r'D:\python\python.exe'.lower():
        raise ValueError('Existing authorized Dpython only')
    if not sys.flags.dont_write_bytecode or not sys.flags.utf8_mode:
        raise ValueError('Use -X utf8 -B')
    closure_path = HERE / 'ROOT_FIXED_PAIRED_SAM_REVIEW.json'
    if digest(closure_path) != ROOT_CLOSURE_SHA:
        raise ValueError('Root closure bytes changed')
    closure = read(closure_path)
    if closure['status'] != 'complete_audited_root_closed_rejected_fixed_protocol':
        raise ValueError('Actual closed rejected protocol required')
    for name, expected in closure['bindings'].items():
        if digest(HERE / name) != expected:
            raise ValueError('Root-closed evidence changed: ' + name)
    preserved = [TASK / 'CURRENT_STATE.json', TASK / 'SETTINGS.json', TASK / 'SUPERVISOR.txt',
                 HERE / 'STATE.json', HERE.parent / 'cold_sam_v1' / 'STATE.json',
                 HERE.parent / 'cold_sam_v1' / 'FREEZE.json']
    before = {str(path): digest(path) for path in preserved}
    sys.path.insert(0, str(TASK))
    from remote import run
    script = '''import hashlib,json
from pathlib import Path
root=Path(''' + repr(REMOTE_ROOT) + ''')
result=root/'CONTROLLER/RESULT.json'
assert hashlib.sha256(result.read_bytes()).hexdigest()==''' + repr(REMOTE_RESULT_SHA) + '''
identity=json.loads((root/'CONTROLLER/CONTROLLER_STARTED.json').read_text())['own_identity']
assert identity['pid']==41884 and identity['start_time_ticks']==1819490
stat=Path('/proc/41884/stat')
live={'pid':41884,'same_created_process':False,'exists':stat.exists()}
if stat.exists():
 text=stat.read_text();fields=text[text.rfind(')')+2:].split()
 live.update(process_state=fields[0],same_created_process=int(fields[19])==1819490)
 assert not (live['same_created_process'] and fields[0] not in ['Z','X']), 'Completed controller unexpectedly live; do not restart'
print(json.dumps({'own_completed_controller':live,'remote_result_sha256':''' + repr(REMOTE_RESULT_SHA) + '''}))
'''
    observed = json.loads(run(REMOTE_PYTHON + ' -X utf8 -B -', script, timeout=30).decode('utf-8'))
    after = {str(path): digest(path) for path in preserved}
    if before != after:
        raise ValueError('Observer did not write evidence; concurrent metadata/evidence changed')
    print(json.dumps({'schema': 'readonly_root_closed_sam_observer_v1',
                      'root_closure_sha256': ROOT_CLOSURE_SHA,
                      'status': closure['status'], 'actual_pair_updates': 2000,
                      'reused_rho0_updates': 1000, 'SAM_updates': 1000,
                      'current_updates': 0, 'saved_audits_complete': 6,
                      'promotion': False, 'readonly_observation': observed,
                      'no_decoder_optimizer_or_process_launch': True,
                      'no_query_truth_read': True, 'metadata_and_evidence_unchanged': True},
                     ensure_ascii=False))

if __name__ == '__main__':
    main()

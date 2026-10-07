"""Recover completed finite metadata only, preserving the original live-file failure."""
from datetime import datetime
import psutil
from common import ROOT,read,write,sha
phase=ROOT/'rank_origin_v23';session=read(phase/'SESSION.json');freeze=read(phase/'OUTER_FREEZE.json')
ident=read(phase/'DRIVER.json')['identity']
def own_alive(record):
    try:
        p=psutil.Process(record['pid'])
        if p.create_time()!=record['created']:return False
        return p.exe()==record['exe'] and p.cmdline()==record['cmdline']
    except psutil.Error:return False
if own_alive(ident):raise RuntimeError('Do not recover a running driver')
for d in read(phase/'LIVE.json')['running'].values():
    if own_alive(d):raise RuntimeError('Own worker still running')
if (phase/'REPORT.json').exists():raise FileExistsError('Completed metadata recovery must not repeat')
failure=read(phase/'DRIVER_FAILED.json')
if 'PermissionError: [WinError 5]' not in failure['traceback'] or 'LIVE.json.partial' not in failure['traceback']:raise ValueError('Different fault requires diagnosis')
expected=len(session['grammar'])*len(session['plans'])+len({f"{c['config']['id']}_{c['fold']}" for c in freeze['selected']})
results=list((phase/'results').glob('*/RESULT.json'))
if len(results)!=expected or list((phase/'results').glob('*/RUN.lock')) or list((phase/'results').glob('*/FAILED.json')):raise ValueError('Incomplete/failed training cannot be finalized')
for name,h in session['sources'].items():
    if sha(phase/'snapshot'/name)!=h:raise ValueError('Frozen source changed')
if sha(phase/'controller.py')!=session['controller_sha256']:raise ValueError('Controller changed')
gate=read(phase/'PRE_METRIC_GATE.json');review=read(phase/'OUTER_REVIEW.json')
if not gate['passed'] or not gate['actual_raw_V22_nine_full_trajectories_exact']:raise ValueError('Pre-truth gate failed')
repair=dict(fault='WinError5 atomic LIVE metadata rename',original_failure_sha256=sha(phase/'DRIVER_FAILED.json'),
    original_driver_identity=ident,own_driver_and_workers_ended=True,complete_results=expected,
    retrained_jobs=0,frozen_source_or_config_changes=False,own_inner_selection_changes=False,
    independent_controller_review_completed=True,pretruth_gate_sha256=sha(phase/'PRE_METRIC_GATE.json'),
    next_phase_write_fix='Retry only PermissionError for atomic status replacement, bounded 5x50ms, after closure of write handle. Do not modify current frozen source.',
    cause_of_transient_file_handle_conflict_not_proven=True)
write(ROOT/'RANK_METADATA_REPAIR.json',repair)
write(phase/'REPORT.json',dict(status='finite_wave_completed_after_metadata_only_recovery',aggregates=review['aggregates'],
    completed_inner=len(session['grammar'])*len(session['plans']),completed_outer=expected-len(session['grammar'])*len(session['plans']),
    local_only=True,new_submission_created=False,finished=datetime.now().astimezone().isoformat(),
    recovery_record=str(ROOT/'RANK_METADATA_REPAIR.json'),original_driver_normal_ended=False,root_independent_audit_pending=True))
print(repair)

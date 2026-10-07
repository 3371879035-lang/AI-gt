"""Inspect and quarantine only terminated, explicitly recorded owned processes."""
import shutil
from datetime import datetime
from pathlib import Path
from common import ROOT,read,write,sha,alive
phase=ROOT/'relation_origin_v34';auditphase=ROOT/'arithmetic_origin_v33'
if (phase/'REPORT.json').exists() or (phase/'DRIVER_FAILED.json').exists():
    raise ValueError('A finished or diagnosed implementation failure is not this recovery')
driver=read(phase/'DRIVER.json');live=read(phase/'LIVE.json')
if alive(driver['identity']) or any(alive(i) for i in live['running'].values()):
    raise ValueError('Owned process still alive; no duplicate or termination')
session=read(phase/'SESSION.json')
for n,h in session['sources'].items():
    if sha(Path(session['snapshot'])/n)!=h:raise ValueError('Frozen source changed')
if sha(phase/'controller.py')!=session['controller_sha256']:raise ValueError('Controller changed')
completed=[read(p) for p in sorted((phase/'results').glob('*/RESULT.json'))]
for r in completed:
    out=phase/'results'/r['id']
    if r['sources']!=session['sources']:raise ValueError('Completed result source')
    for n,k in [('model.pkl','model_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256')]:
        if sha(out/n)!=r[k]:raise ValueError('Completed artifact changed')
stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
quarantine=phase/'interrupted'/stamp
quarantine.mkdir(parents=True,exist_ok=False)
locked=sorted((phase/'results').glob('*/RUN.lock'));interrupted=[]
for lock in locked:
    jid=lock.parent.name
    if jid not in live['running'] or alive(live['running'][jid]):raise ValueError('Unrecorded/still active job')
    job=read(phase/'jobs'/(jid+'.json'));expected=Path(job['out']).resolve()
    if expected!=lock.parent.resolve() or expected.parent!=(phase/'results').resolve():
        raise ValueError('Not an explicitly owned output')
    if (expected/'RESULT.json').exists() or (expected/'FAILED.json').exists():
        raise ValueError('Do not move completed/failed training evidence')
    destination=(quarantine/'jobs'/jid).resolve()
    if not destination.is_relative_to(quarantine.resolve()):raise ValueError('Quarantine boundary')
    destination.parent.mkdir(exist_ok=True)
    shutil.move(str(expected),str(destination))
    interrupted.append(dict(id=jid,old_identity=live['running'][jid],original_partial_path=str(destination),job_sha256=sha(phase/'jobs'/(jid+'.json'))))
for name in ('DRIVER.json','DRIVER.lock','LIVE.json','driver.log','driver.stderr.log'):
    p=phase/name
    if p.exists():shutil.copy2(p,quarantine/name)
(phase/'DRIVER.lock').unlink(missing_ok=True)
audit=read(auditphase/'AUDIT_DRIVER.json')
if alive(audit['identity']) or (auditphase/'AUDIT_COMPLETED.json').exists() or (auditphase/'AUDIT_FAILED.json').exists():
    raise ValueError('Audit recovery not applicable; do not duplicate')
aq=auditphase/'interrupted_audit'/stamp;aq.mkdir(parents=True,exist_ok=False)
for name in ('AUDIT_DRIVER.json','audit.log'):shutil.copy2(auditphase/name,aq/name)
record=dict(status='recorded_processes_terminated_without_completion_or_python_traceback',
    cause='unknown; no OOM or outside-process attribution established',time=datetime.now().astimezone().isoformat(),
    original_graph_driver=driver['identity'],original_audit=audit['identity'],
    original_audit_source_sha256=audit['source_sha256'],audit_source_unchanged=sha(ROOT/'audit_arithmetic_v33.py')==audit['source_sha256'],
    original_audit_evidence_archive=str(aq),graph_quarantine=str(quarantine),
    preserved_completed_jobs=len(completed),completed_result_hashes={r['id']:sha(phase/'results'/r['id']/'RESULT.json') for r in completed},
    interrupted_jobs=interrupted,duplicate_completed_training_count=0,
    source_config_seed_reward_unchanged=True,all_owned_recorded_processes_checked_dead=True,
    new_launch_method='native Windows Start-Process -WindowStyle Hidden; cause remains unknown',
    audit_restart_scope='unfinished full audit; no finished audit repeated; all immutable results preserved')
write(ROOT/'GRAPH_AUDIT_INTERRUPTION_RECOVERY.json',record)
print(dict(preserved_completed=len(completed),interrupted=len(interrupted),all_owned_dead=True,launch_ready=True))

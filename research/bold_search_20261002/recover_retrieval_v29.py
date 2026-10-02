"""Resume only interrupted blind refits; preserve unknown-exit evidence and freeze."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse,json,sys,traceback,shutil
from pathlib import Path
from datetime import datetime
import psutil
PHASE=Path(__file__).resolve().parent/'retrieval_origin_v29'
sys.path.insert(0,str(PHASE))
import controller as c
from common import read,write,sha,identity

def exact_alive(r):
    try:
        p=psutil.Process(r['pid'])
        if p.create_time()!=r['created']:return False
        return p.exe()==r['exe'] and p.cmdline()==r['cmdline']
    except psutil.NoSuchProcess:return False
    # AccessDenied is deliberately not interpreted as dead.

def run():
    if (PHASE/'REPORT.json').exists():raise RuntimeError('Report already complete')
    if (PHASE/'RECOVERY_COMPLETED.json').exists():raise RuntimeError('Recovery already completed')
    if (PHASE/'RECOVERY_DRIVER.json').exists() and exact_alive(read(PHASE/'RECOVERY_DRIVER.json')['identity']):
        raise RuntimeError('Recovery already running')
    original=read(PHASE/'DRIVER.json');live=read(PHASE/'LIVE.json')
    records={'original_driver':original['identity'],**live['running']}
    for name,r in records.items():
        if exact_alive(r):raise RuntimeError('Recorded own process still alive: '+name)
    s=read(PHASE/'SESSION.json');frozen=read(PHASE/'OUTER_FREEZE.json')
    if sha(PHASE/'controller.py')!=s['controller_sha256']:raise ValueError('Controller changed')
    for name,digest in s['sources'].items():
        if sha(Path(s['snapshot'])/name)!=digest:raise ValueError('Frozen source changed')
    if len(list((PHASE/'results').glob('inner_*/RESULT.json')))!=45:raise ValueError('Incomplete inner feedback')
    refs={}
    for x in frozen['selected']:
        j=c.job(x['config'],x['fold'],'outer',x['steps']);refs[j['id']]=j
    timestamp=datetime.now().astimezone().strftime('%Y%m%d_%H%M%S')
    dest=PHASE/'interrupted_attempts'/timestamp;dest.mkdir(parents=True,exist_ok=False)
    for name in ('DRIVER.json','LIVE.json','DRIVER.lock','driver.log','driver.stderr.log'):
        p=PHASE/name
        if p.exists():shutil.copy2(p,dest/name)
    completed=[];pending=[];interrupted=[]
    for name,j in refs.items():
        out=Path(j['out'])
        if out.resolve().parent!=(PHASE/'results').resolve():raise ValueError('Unsafe output path')
        if (out/'FAILED.json').exists():raise RuntimeError('Worker failure requires diagnosis: '+name)
        if (out/'RESULT.json').exists():
            r=read(out/'RESULT.json')
            if r['sources']!=s['sources'] or r['config']!=j['config'] or r['steps']!=j['fixed_steps']:
                raise ValueError('Completed refit no longer matches freeze')
            for file,key in [('model.pkl','model_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256')]:
                if sha(out/file)!=r[key]:raise ValueError('Completed refit changed')
            completed.append(name);continue
        if out.exists():
            if name not in records:raise RuntimeError('Unrecorded partial worker requires manual identity check: '+name)
            out.rename(dest/name)
            log=PHASE/'logs'/(name+'.log')
            if log.exists():shutil.copy2(log,dest/(name+'.log'))
            interrupted.append(name)
        pending.append(j)
    write(PHASE/'RECOVERY_EVIDENCE.json',dict(original_driver=original,original_live=live,
          checked_recorded_processes=list(records),all_recorded_identities_dead=True,
          preserved_attempts=str(dest),completed_not_retrained=completed,
          interrupted_no_RESULT=interrupted,pending=[j['id'] for j in pending],
          cause='Unknown: no DRIVER_FAILED and driver stderr empty; no claim of OOM or model failure.',
          freeze_sha256=sha(PHASE/'OUTER_FREEZE.json'),session_sha256=sha(PHASE/'SESSION.json'),
          model_graph_epoch_and_sources_unchanged=True))
    (PHASE/'DRIVER.lock').rename(dest/'original_stale_DRIVER.lock')
    fd=os.open(PHASE/'RECOVERY.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    write(PHASE/'RECOVERY_DRIVER.json',dict(identity=identity(os.getpid()),started=datetime.now().astimezone().isoformat()))
    try:
        stats=c.batch(pending,'recovered_frozen_blind_refits')
        aggregates=c.review();c.replay()
        write(PHASE/'REPORT.json',dict(status='finite_wave_completed_after_interrupted_driver_recovery',
          recovery_batch=stats,original_wave_timings_unavailable=True,
          inner_unique_jobs=45,outer_unique_jobs=len(refs),aggregates=aggregates,
          new_submission_created=False,local_only=True,
          finished=datetime.now().astimezone().isoformat(),
          recovery_evidence_sha256=sha(PHASE/'RECOVERY_EVIDENCE.json')))
        write(PHASE/'RECOVERY_COMPLETED.json',dict(passed=True,original_driver_not_restarted=True,
             completed_jobs_not_retrained=len(completed),interrupted_attempts_preserved=len(interrupted)))
    except Exception:
        write(PHASE/'RECOVERY_FAILED.json',dict(traceback=traceback.format_exc()));raise
    finally:(PHASE/'RECOVERY.lock').unlink(missing_ok=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['run']);parser.parse_args();run()

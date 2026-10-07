"""Finite six-head dispatcher; shared14 admission and external metric process."""
from pathlib import Path
import os,sys,time,argparse,subprocess,traceback,json
import resource_gate as resources
from head_common import read,sha,check,identity,sources,verify_runtime,save
def snapshot(path):
    s=read(path);sources(s);root=Path(s['root']);r=verify_runtime(s['runtime_session_path']);live=resources.read(root/'HEAD_LIVE.json') if (root/'HEAD_LIVE.json').exists() else dict(running={})
    running={k:v for k,v in live['running'].items() if resources.alive(v)};completed=sum((Path(read(p)['out'])/'RESULT.json').exists() for p in r['jobs']);failed=sum((Path(read(p)['out'])/'FAILED.json').exists() for p in r['jobs'])
    return dict(status='completed' if (root/'HEAD_COMPLETED.json').exists() else ('training' if running else 'prepared'),completed=completed,required=6,failed=failed,workers=len(running),queued=6-completed-failed-len(running))
def completed(jp,runtime):
    check(jp,runtime['job_sha256'][str(jp)]);j=read(jp);o=Path(j['out']);rec=read(o/'RESULT.json')
    if rec['status']!='completed' or rec['job_sha256']!=sha(jp) or rec['runtime_session_sha256']!=sha(j['runtime_session_path']) or rec['source_hashes']!=runtime['sources'] or rec['completed_epochs']!=120 or rec['query_truth_physically_absent'] is not True or rec['checkpoint_selection_performed'] is not False:raise ValueError('Unlabelled head completed gate')
    for stem in ('checkpoint_manifest','curves'):check(rec[stem+'_path'],rec[stem+'_sha256'])
    archive=read(rec['checkpoint_manifest_path'])
    if archive['checkpoint_epochs']!=list(range(0,121,10)):raise ValueError('13 real completed checkpoints required')
    for p in archive['checkpoints']:
        for stem in ('model','prediction','curve','training_state'):check(p[stem+'_path'],p[stem+'_sha256'])
        if p['training_state_label_free'] is not True or p['actual_optimizer_and_RNG_saved'] is not True:raise ValueError('Real label-free optimizer/RNG archive required')
    return rec
def run(path,resume_interrupted=False):
    s=read(path);root=Path(s['root']);owner=identity();root.mkdir(parents=True,exist_ok=True)
    old=resources.read(root/'HEAD_DRIVER.json') if (root/'HEAD_DRIVER.json').exists() else None
    if old and resources.alive(old):raise ValueError('Existing matching finite head driver alive')
    if (root/'HEAD_COMPLETED.json').exists():raise ValueError('Completed head phase must not repeat')
    runroot=root/'driver_runs'/(str(owner['pid'])+'_'+str(owner['created']).replace('.','_'));runroot.mkdir(parents=True,exist_ok=True)
    driver=dict(**owner,source=str(Path(__file__).resolve()),source_sha256=sha(__file__),first_action_before_data_or_optimizer=True,resume_interrupted_explicitly_authorized=bool(resume_interrupted))
    save(runroot/'HEAD_DRIVER.json',driver);resources.save(root/'HEAD_DRIVER.json',driver)
    sources(s);check(s['runtime_session_path'],s['runtime_session_sha256']);check(s['metric_session_path'],s['metric_session_sha256']);check(s['cache_completed_path'],s['cache_completed_sha256'])
    runtime=verify_runtime(s['runtime_session_path']);cache_driver=resources.read(s['cache_driver_path'])
    if resources.alive(cache_driver):raise ValueError('Old cache driver must normally end before head phase')
    alias=Path(s['shared_LIVE_path']).resolve()
    if alias!=resources.TASK_ROOT/'baseline_recovery/composed_risk_v1/LIVE.json':raise ValueError('Head SID must count in exact shared C063 LIVE')
    previous=resources.read(alias) if alias.exists() else dict(running={});active={k:v for k,v in previous['running'].items() if resources.alive(v)}
    if active:raise ValueError('Previous own cache worker still alive; do not overlap cache/head phases')
    children={};done=set();jobs={read(p)['id']:p for p in runtime['jobs']}
    try:
        while True:
            sources(s)
            for jid,jp in jobs.items():
                out=Path(read(jp)['out'])
                if (out/'RESULT.json').exists() and jid not in done:completed(jp,runtime);done.add(jid)
                elif (out/'FAILED.json').exists() and not resume_interrupted:raise RuntimeError('Preserve failed evidence; require explicit bound optimizer/RNG resume '+jid)
            for jid,r in list(active.items()):
                if resources.alive(r):continue
                child=children.pop(jid,None)
                if child:child.wait()
                del active[jid]
                if jid not in done:raise RuntimeError('Own head worker ended without RESULT '+jid)
            live=dict(running=active,phase='unlabelled_head_v2',completed=len(done),required=6,queued=6-len(done)-len(active),updated_epoch=time.time())
            resources.save(alias,live);resources.save(root/'HEAD_LIVE.json',live)
            if len(done)==6 and not active:
                gate=dict(passed=True,completed=6,runtime_session_sha256=s['runtime_session_sha256'],metric_session_sha256=s['metric_session_sha256'],sources=s['sources'],query_truth_read=False,checkpoints_completed=78)
                save(root/'HEAD_TRAINING_GATE.json',gate)
                # Fresh independent process: only this metric process routes own-inner truth.
                cmd=[s['python'],'-X','utf8','-B',str(Path(s['snapshot'])/'head_metric.py'),'--session',s['metric_session_path']]
                with open(root/'metric.log','ab') as f,open(root/'metric.stderr','ab') as e:
                    result=subprocess.run(cmd,stdout=f,stderr=e,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
                if result.returncode:raise RuntimeError('External metric process failed; artifacts preserved')
                save(root/'HEAD_COMPLETED.json',dict(status='completed',trained_jobs=6,archived_checkpoints=78,runtime_session_sha256=s['runtime_session_sha256'],metric_session_sha256=s['metric_session_sha256'],sources=s['sources'],official_or_outer_truth_used=False));break
            if s.get('stop_at_epoch') and time.time()>=s['stop_at_epoch']:
                resources.save(root/'HEAD_STOPPED.json',dict(reason='Authorised11:00 deadline; no new starts',completed=len(done),running=active,all_partial_preserved=True));break
            for jid,jp in jobs.items():
                if jid in done or jid in active:continue
                if len(active)>=s['max_local_workers']:break
                with resources.start_lock(owner) as locked:
                    if not locked:break
                    rs=resources.resource_snapshot(limit=14,cpu_limit=92.,free_min=3.)
                    if not rs['start_allowed']:break
                    j=read(jp);o=Path(j['out']);o.mkdir(parents=True,exist_ok=True)
                    command=[s['python'],'-X','utf8','-B',str(Path(s['snapshot'])/'head_worker.py'),'--job',jp]
                    proofs=sorted((o/'checkpoints').glob('epoch*/CHECKPOINT.json'))
                    if proofs:
                        if not resume_interrupted:raise ValueError('Partial checkpoint requires explicit resume; no weight reset')
                        checkpoint=read(proofs[-1])
                        for stem in ('model','prediction','curve','training_state'):check(checkpoint[stem+'_path'],checkpoint[stem+'_sha256'])
                        command.extend(['--resume-from',checkpoint['training_state_path']])
                    elif (o/'FAILED.json').exists():raise ValueError('Failed worker has no committed training state; preserve and fail closed')
                    with open(o/'worker.log','ab') as f,open(o/'worker.stderr','ab') as e:
                        p=subprocess.Popen(command,stdout=f,stderr=e,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
                    import psutil
                    q=psutil.Process(p.pid);r=dict(pid=q.pid,created=q.create_time(),exe=q.exe(),cmdline=q.cmdline())
                    if not resources.owned(r):raise RuntimeError('Spawned head identity outside task')
                    active[jid]=r;children[jid]=p
                    live=dict(running=active,phase='unlabelled_head_v2',completed=len(done),required=6,queued=6-len(done)-len(active),updated_epoch=time.time())
                    resources.save(alias,live);resources.save(root/'HEAD_LIVE.json',live)
            time.sleep(2.)
    except Exception:
        failed=dict(traceback=traceback.format_exc(),running=active,completed=len(done),all_partial_preserved=True,resume_interrupted_explicit=bool(resume_interrupted))
        save(runroot/'HEAD_DRIVER_FAILED.json',failed)
        if not (root/'HEAD_DRIVER_FAILED.json').exists():save(root/'HEAD_DRIVER_FAILED.json',failed)
        raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('run','snapshot'));p.add_argument('--session',required=True);p.add_argument('--resume-interrupted',action='store_true');a=p.parse_args()
    if a.action=='run':run(a.session,a.resume_interrupted)
    else:print(json.dumps(snapshot(a.session),ensure_ascii=False,indent=2))

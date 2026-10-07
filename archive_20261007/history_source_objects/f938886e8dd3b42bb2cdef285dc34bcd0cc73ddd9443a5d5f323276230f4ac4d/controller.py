"""Numerical recovery: retain five original inner jobs, train only missing one.

Six label-blind refits bind their actual source group. No old session,
snapshot, result, failed artifact or log is edited or relabeled.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse,hashlib,json,shutil,subprocess,time,traceback
from pathlib import Path
from datetime import datetime
import numpy as np,psutil
ROOT=Path(__file__).resolve().parent;PRIOR=ROOT.parent/'history_crossfit';PYTHON=Path('D:/python/python.exe')
SETTINGS=ROOT.parent/'SETTINGS.json'
SOURCES=['rfr_model.py','legacy_rfr.py','high_precision.py','worker.py','full_export.py','verify_saved.py','metrics.py']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.partial')
    tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    for attempt in range(5):
        try:os.replace(tmp,p);return
        except PermissionError:
            if attempt==4:raise
            time.sleep(.05)
def identity(pid):
    p=psutil.Process(pid);return dict(pid=pid,created=p.create_time(),exe=p.exe(),cmdline=p.cmdline())
def alive(d):
    try:
        p=psutil.Process(d['pid'])
        if p.create_time()!=d['created']:return False
        return p.exe()==d['exe'] and p.cmdline()==d['cmdline']
    except psutil.Error:return False
def start_allowed(cpu,free,settings,stopped=False):return not stopped and cpu<=float(settings.get('CPU_percent_start_limit',92)) and free>=float(settings.get('free_RAM_start_min_GiB',3))
def stop_reason(settings):
    if (ROOT/'STOP').exists():return 'own_STOP_requested'
    if time.time()>=datetime.fromisoformat(settings.get('deadline_beijing','2026-10-03T11:00:00+08:00')).timestamp():return 'authorized_deadline_reached'
    return None
class OwnStop(RuntimeError):pass
def artifact(path,group):
    path=Path(path);r=read(path/'RESULT.json')
    for n,f in [('model.pkl','model_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256')]:
        if sha(path/n)!=r[f]:raise ValueError('Artifact drift '+str(path))
    return dict(path=str(path),source_group=group,result_sha256=sha(path/'RESULT.json'),id=r['id'],config=r['config'],fold=r['fold'],steps=r['steps'],stage=r['stage'])
def validate(ref,s):
    path=Path(ref['path']);r=read(path/'RESULT.json');group=s['source_groups'][ref['source_group']]
    if sha(path/'RESULT.json')!=ref['result_sha256'] or r['sources']!=group['sources']:raise ValueError('Per-job source/result binding mismatch')
    for n,h in group['sources'].items():
        if sha(Path(group['snapshot'])/n)!=h:raise ValueError('Actual per-job snapshot changed')
    if r['data_sha256']!=s['plans'][ref['fold']][ref['stage']+'_sha256']:raise ValueError('Per-job data binding mismatch')
    return r
def prepare():
    if (ROOT/'SESSION.json').exists():raise FileExistsError('Recovery already prepared')
    if not read(ROOT/'TESTS.json')['passed'] or not read(ROOT/'PROTOCOL_TESTS.json')['passed'] or not read(ROOT/'PRIOR_IDENTITY_AND_FAILURE.json')['all_recorded_own_identities_ended']:raise ValueError('Necessary recovery gates absent')
    prior=read(PRIOR/'SESSION.json');proof=read(ROOT/'PRIOR_IDENTITY_AND_FAILURE.json')
    if sha(PRIOR/'SESSION.json')!=proof['prior_SESSION_sha256']:raise ValueError('Old session changed')
    if alive(read(PRIOR/'DRIVER.json')) or any(alive(i) for i in read(PRIOR/'LIVE.json')['running'].values()):raise ValueError('Recorded own process still active')
    snap=ROOT/'snapshot';snap.mkdir();sources={}
    for n in SOURCES:shutil.copy2(ROOT/n,snap/n);sources[n]=sha(snap/n)
    groups=dict(original=dict(snapshot=prior['snapshot'],sources=prior['sources'],session=str(PRIOR/'SESSION.json'),session_sha256=sha(PRIOR/'SESSION.json')),
                repaired=dict(snapshot=str(snap),sources=sources))
    refs=[artifact(Path(x['path']).parent,'original') for x in proof['completed_to_preserve']]
    if len(refs)!=5 or any(r['stage']!='inner' for r in refs):raise ValueError('Expected five completed original inner jobs')
    missing='inner_RFR_crossfit_dev2'
    if any(r['id']==missing for r in refs) or not (PRIOR/'results'/missing/'FAILED.json').exists():raise ValueError('Expected one missing failed job')
    session=dict(source_groups=groups,plans=prior['plans'],historical=prior['historical'],legacy_representation_controls=prior['legacy_representation_controls'],
       metric_refs=prior['metric_refs'],grammar=prior['grammar'],seed=prior['seed'],original_inner_refs=refs,missing_inner=missing,max_workers=1,
       original_completed_jobs_retrained=0,prior_failure_evidence=proof,controller_sha256=sha(__file__),development_folds_reused=True,
       original_confirmation_used=False,official_reward_used=False,original_source_binding_preserved=True)
    for r in refs:validate(r,session)
    write(ROOT/'SESSION.json',session);write(ROOT/'PHASE.json',dict(status='numerical_recovery_prepared_not_running',preserved_inner=5,pending_inner=1,pending_blind_outer=6))
def job(cfg,fold,stage,group,steps=None):
    s=read(ROOT/'SESSION.json');g=s['source_groups'][group];jid=f'{stage}_{cfg["id"]}_{fold}'
    return dict(id=jid,fold=fold,stage=stage,config=cfg,seed=s['seed'],fixed_steps=steps,sources=g['sources'],source_group=group,
                data=s['plans'][fold][stage],data_sha256=s['plans'][fold][stage+'_sha256'],out=str(ROOT/'results'/jid))
def batch(jobs,stage):
    pending=list(jobs);active=None;s=read(ROOT/'SESSION.json')
    for j in jobs:write(ROOT/'jobs'/(j['id']+'.json'),j)
    while pending or active:
        settings=read(SETTINGS);reason=stop_reason(settings)
        if reason:
            stopped=[]
            if active:
                p,log,j,i=active
                if alive(i):p.terminate();stopped.append(i)
                try:p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    if alive(i):p.kill()
                log.close()
            write(ROOT/'STOPPED.json',dict(reason=reason,own_identities_only=True,stopped=stopped));raise OwnStop(reason)
        if active and active[0].poll() is not None:
            p,log,j,i=active;log.close();active=None
            if p.returncode:raise RuntimeError('Numerical recovery worker failed '+j['id'])
        cpu=psutil.cpu_percent(interval=.05);free=psutil.virtual_memory().available/2**30
        if pending and active is None and start_allowed(cpu,free,settings,stop_reason(settings) is not None):
            j=pending.pop(0);out=Path(j['out'])
            if (out/'RESULT.json').exists():validate(artifact(out,j['source_group']),s);continue
            if (out/'FAILED.json').exists() or (out/'RUN.lock').exists():raise ValueError('Recovery result failed/running; diagnose before retry')
            logpath=ROOT/'logs'/(j['id']+'.log');logpath.parent.mkdir(exist_ok=True);log=logpath.open('w',encoding='utf-8')
            source=s['source_groups'][j['source_group']]['snapshot']
            p=subprocess.Popen([str(PYTHON),'-X','utf8','-B',str(Path(source)/'worker.py'),'--job',str(ROOT/'jobs'/(j['id']+'.json'))],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
            active=p,log,j,identity(p.pid)
        write(ROOT/'LIVE.json',dict(stage=stage,running={active[2]['id']:active[3]} if active else {},queued=len(pending),cpu_percent=cpu,free_RAM_GiB=free,at=datetime.now().astimezone().isoformat(),max_workers=1))
        time.sleep(.1)
def all_inner(s):
    refs=list(s['original_inner_refs'])+[artifact(ROOT/'results'/s['missing_inner'],'repaired')]
    for r in refs:validate(r,s)
    return refs
def freeze_outer():
    s=read(ROOT/'SESSION.json');choices=[]
    for ref in all_inner(s):
        r=validate(ref,s);curves=read(Path(ref['path'])/'CURVES.json')
        if r['steps'] not in [row['step'] for row in curves]:raise ValueError('Selected uncompleted depth')
        group='original' if r['config']['id']=='RFR_absolute' else 'repaired'
        choices.append(dict(fold=r['fold'],config=r['config'],steps=r['steps'],inner_ref=ref,outer_source_group=group,inner_source_group=ref['source_group'],numerical_solver_repair_only=group=='repaired'))
    write(ROOT/'OUTER_FREEZE.json',dict(selected=choices,session_sha256=sha(ROOT/'SESSION.json'),own_inner_completed_depth_only=True,outer_reward_used=False));return choices
def pre_metric_gate():
    s=read(ROOT/'SESSION.json');f=read(ROOT/'OUTER_FREEZE.json');rows=[];checks=[]
    if f['session_sha256']!=sha(ROOT/'SESSION.json') or len(f['selected'])!=6:raise ValueError('Frozen recovery changed')
    for c in f['selected']:
        ref=artifact(ROOT/'results'/f'outer_{c["config"]["id"]}_{c["fold"]}',c['outer_source_group']);r=validate(ref,s);ir=validate(c['inner_ref'],s)
        if r['config']!=ir['config'] or r['steps']!=ir['steps'] or not r['query_labels_physically_absent']:raise ValueError('Frozen blind selection changed')
        for item in (ref,c['inner_ref']):
            stage=item['stage'];data=s['plans'][item['fold']][stage];source=s['source_groups'][item['source_group']]['snapshot']
            subprocess.run([str(PYTHON),'-X','utf8','-B',str(ROOT/'snapshot'/'verify_saved.py'),'--out',item['path'],'--source',source,'--data',data],check=True,creationflags=subprocess.CREATE_NO_WINDOW)
        if c['config']['id']=='RFR_absolute':
            for stage,item in [('inner',c['inner_ref']),('outer',ref)]:
                old=s['legacy_representation_controls'][c['fold']][stage];rr=read(old['result'])
                if sha(old['result'])!=old['result_sha256'] or sha(old['curves'])!=old['curves_sha256']:raise ValueError('Actual legacy reference changed')
                if read(Path(item['path'])/'CURVES.json')!=read(old['curves']) or item['steps']!=rr['steps']:raise ValueError('Actual legacy complete trajectory differs')
                p=dict(np.load(Path(item['path'])/'prediction.npz',allow_pickle=False));op=dict(np.load(old['prediction'],allow_pickle=False))
                if any(not np.array_equal(p[k],op[k]) for k in p):raise ValueError('Actual legacy prediction/ID differs')
                checks.append(dict(fold=c['fold'],stage=stage,full_trajectory_prediction_ID_depth_exact=True,actual_source_job=old['id']))
        rows.append(dict(**ref,sources=r['sources'],config=r['config'],steps=r['steps']))
    for fold,h in s['historical'].items():
        ids=np.load(s['plans'][fold]['outer'],allow_pickle=False)['query_ids']
        oldplan=read(Path('D:/AI+钢铁/research/bold_search_20261002/column_origin_v32/SESSION.json'))['plans'][fold]
        if sha(oldplan['outer'])!=oldplan['outer_sha256']:raise ValueError('Actual T2 source capsule drift')
        legal_parent=np.load(oldplan['outer'],allow_pickle=False)['query_x'][:,22:24]
        for role in ('strong_outer','T2_outer'):
            ref=h[role]
            if sha(ref['result'])!=ref['result_sha256'] or sha(ref['prediction'])!=ref['prediction_sha256'] or sha(ref['model'])!=ref['model_sha256']:raise ValueError('Historical control drift')
            if not np.array_equal(np.load(ref['prediction'],allow_pickle=False)['query_ids'],ids):raise ValueError('Historical fold IDs differ')
            if role=='T2_outer' and not np.array_equal(np.load(ref['prediction'],allow_pickle=False)['prediction'],legal_parent):raise ValueError('Actual T2 differs from lawful source capsule')
    write(ROOT/'PRE_METRIC_GATE.json',dict(passed=True,all_blind_complete=True,query_truth_opened=False,blind_artifacts=rows,actual_legacy_checks=checks,
        per_job_actual_source_validated=True,preserved_original_inner_refs=s['original_inner_refs'],gate_timestamp=datetime.now().astimezone().isoformat()))
def run():
    s=read(ROOT/'SESSION.json')
    if (ROOT/'COMPLETED.json').exists() or (ROOT/'DRIVER_FAILED.json').exists():raise ValueError('Completed/failed recovery cannot restart blindly')
    if sha(__file__)!=s['controller_sha256']:raise ValueError('Frozen controller changed')
    lock=ROOT/'DRIVER.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd);write(ROOT/'DRIVER.json',identity(os.getpid()))
    try:
        cfg=next(c for c in s['grammar'] if c['id']=='RFR_crossfit');batch([job(cfg,'dev2','inner','repaired')],'only_missing_inner_dev2')
        choices=freeze_outer();batch([job(c['config'],c['fold'],'outer',c['outer_source_group'],c['steps']) for c in choices],'six_frozen_blind_refits')
        pre_metric_gate();subprocess.run([str(PYTHON),'-X','utf8','-B',str(ROOT/'snapshot'/'metrics.py'),'--phase',str(ROOT)],check=True,creationflags=subprocess.CREATE_NO_WINDOW)
        write(ROOT/'COMPLETED.json',dict(preserved_inner=5,new_inner=1,new_blind_outer=6,original_completed_jobs_retrained=0,source_binding_per_job=True))
    except OwnStop:pass
    except Exception:write(ROOT/'DRIVER_FAILED.json',dict(traceback=traceback.format_exc()));raise
    finally:lock.unlink(missing_ok=True)
def snapshot():
    d=read(ROOT/'DRIVER.json') if (ROOT/'DRIVER.json').exists() else None
    print(json.dumps(dict(driver=d,driver_alive=alive(d) if d else False,stage=read(ROOT/'LIVE.json') if (ROOT/'LIVE.json').exists() else None,
        preserved_inner=5,new_completed=len(list((ROOT/'results').glob('*/RESULT.json'))),completed=(ROOT/'COMPLETED.json').exists(),failed=(ROOT/'DRIVER_FAILED.json').exists()),ensure_ascii=False,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=('prepare','run','snapshot'));a=p.parse_args();{'prepare':prepare,'run':run,'snapshot':snapshot}[a.command]()

"""Short shared start transaction for recorded workers in this one task."""
from pathlib import Path
from contextlib import contextmanager
import json,os,time,hashlib
TASK_ROOT=Path('D:/AI+钢铁/research/overnight_breakthrough_20261003').resolve()
START_LOCK=TASK_ROOT/'WORKER_START.lock'
DEFAULT_STATES=[TASK_ROOT/'baseline_recovery/composed_risk_v1/LIVE.json',TASK_ROOT/'representation_recovery_v1/LIVE.json',TASK_ROOT/'orchestration/deep_v2_run/LIVE.json',TASK_ROOT/'orchestration/deep_v2_run/STATE.json']
class IdentityReadUncertain(RuntimeError):pass

def identity():
    import psutil
    p=psutil.Process(os.getpid())
    return dict(pid=p.pid,created=p.create_time(),exe=p.exe(),cmdline=p.cmdline())

def owned(record):
    if not isinstance(record,dict) or not all(k in record for k in ('pid','created','exe','cmdline')):return False
    command=record['cmdline']
    prefix=str(TASK_ROOT).replace('\\','/').lower()+'/'
    return isinstance(command,list) and any(str(v).replace('\\','/').lower().startswith(prefix) for v in command)

def alive(record):
    """Creation checked before exe/cmdline; never enumerate any processes."""
    if not owned(record):return False
    import psutil
    try:
        p=psutil.Process(int(record['pid']))
        if abs(p.create_time()-float(record['created']))>.001:return False
        return p.exe().lower()==record['exe'].lower() and p.cmdline()==record['cmdline'] and p.is_running()
    except psutil.NoSuchProcess:return False
    except (psutil.Error,ValueError,TypeError) as e:raise IdentityReadUncertain('Recorded own identity cannot be verified; starts denied') from e

def read(path):
    path=Path(path)
    for attempt in range(5):
        try:return json.loads(path.read_text(encoding='utf-8-sig'))
        except (PermissionError,json.JSONDecodeError):
            if attempt==4:raise
            time.sleep(.05)

def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.'+str(os.getpid())+'.partial')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    for attempt in range(5):
        try:os.replace(temp,path);return
        except PermissionError:
            if attempt==4:raise
            time.sleep(.05)

def recorded_workers(paths=DEFAULT_STATES):
    records=[]
    for path in paths:
        path=Path(path).resolve()
        if not path.is_relative_to(TASK_ROOT):raise ValueError('Recorded resource state is outside this task')
        if not path.exists():continue
        z=read(path)
        running=z.get('running',{})
        if isinstance(running,dict):records.extend(running.values())
        jobs=z.get('jobs',{})
        if isinstance(jobs,dict):records.extend(v.get('active_identity') for v in jobs.values() if isinstance(v,dict) and v.get('active_identity'))
        active=z.get('active',{})
        if isinstance(active,dict):
            for v in active.values():
                if isinstance(v,dict):records.append(v.get('identity',v))
    unique={}
    for r in records:
        if not owned(r):raise ValueError('Unknown or foreign recorded worker identity; start denied')
        if alive(r):unique[(int(r['pid']),float(r['created']))]=r
    return list(unique.values())

def resource_snapshot(paths=DEFAULT_STATES,limit=14,cpu_limit=92.,free_min=3.):
    import psutil
    workers=recorded_workers(paths)
    cpu=float(psutil.cpu_percent(interval=.1));free=float(psutil.virtual_memory().available/1024**3)
    return dict(task_workers=len(workers),limit=limit,cpu_percent=cpu,free_RAM_GiB=free,
        start_allowed=len(workers)<limit and cpu<=cpu_limit and free>=free_min,
        recorded_identity_count=len(workers))

@contextmanager
def start_lock(owner=None):
    """No waiting and no auto deletion of an existing/half-written lock."""
    owner=owner or identity()
    if not owned(owner):raise ValueError('Start-lock owner is outside this task')
    if START_LOCK.resolve()!=TASK_ROOT/'WORKER_START.lock':raise ValueError('Unexpected shared lock target')
    record=dict(schema='own_task_worker_start_v1',scope_root=str(TASK_ROOT),owner=owner,created_epoch=time.time())
    encoded=(json.dumps(record,ensure_ascii=False,sort_keys=True)+'\n').encode('utf-8')
    try:fd=os.open(START_LOCK,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:
        yield False;return
    try:
        with os.fdopen(fd,'wb') as handle:handle.write(encoded);handle.flush();os.fsync(handle.fileno())
        yield True
    finally:
        # Only release this transaction's own exact fixed-path lock. If another
        # file replaced it, preserve the file and fail closed.
        try:
            if START_LOCK.read_bytes()==encoded:START_LOCK.unlink()
        except FileNotFoundError:pass

def lock_status():
    if not START_LOCK.exists():return dict(exists=False)
    try:
        z=read(START_LOCK);r=z.get('owner')
        return dict(exists=True,complete_identity=owned(r),matching_owner_alive=alive(r) if owned(r) else None,
            scope_matches=z.get('scope_root')==str(TASK_ROOT),automatic_stale_removal=False)
    except IdentityReadUncertain:return dict(exists=True,complete_identity=True,matching_owner_alive=None,identity_status='unknown',automatic_stale_removal=False)
    except (OSError,json.JSONDecodeError):return dict(exists=True,complete_identity=False,automatic_stale_removal=False)

"""Zero-fit retry identities and preserved lock history; no numerical imports."""
import pathlib,json,uuid,os,contextlib
@contextlib.contextmanager
def ownership_mutex(home):
    """Kernel-released onebyte mutex serializes lock stale recovery races."""
    home=pathlib.Path(home);f=(home/'COLD_LOCK_MUTEX.bin').open('a+b')
    if f.tell()==0:f.write(b'0');f.flush()
    f.seek(0)
    try:
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:
        f.close();raise RuntimeError('Owned lock-management mutex busy')
    try:yield
    finally:
        f.seek(0)
        if os.name=='nt':msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
        else:fcntl.flock(f.fileno(),fcntl.LOCK_UN)
        f.close()
def read(path):return json.loads(pathlib.Path(path).read_text(encoding='utf-8'))
def write_exclusive(path,value):
    with pathlib.Path(path).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2)
def inspect_identity(old,lookup):
    required=('pid','create_time','executable','cmdline')
    if any(k not in old for k in required):raise ValueError('Incomplete previous process identity; cannot prove exit')
    current=lookup(int(old['pid']))
    if current is None:return dict(exited=True,reason='PID no longer exists',previous=old)
    if any(k not in current for k in required):raise ValueError('Current process identity unavailable; fail closed')
    if float(current['create_time'])!=float(old['create_time']):return dict(exited=True,reason='PID reused with distinct creation time; old identity exited',previous=old,current=current)
    # Matching PID/create means still alive even if executable/cmdline drift;
    # such drift is not authorization to ignore a live previous attempt.
    return dict(exited=False,reason='Same PID/create_time alive',exact_exe_cmdline=current['executable']==old['executable'] and current['cmdline']==old['cmdline'],previous=old,current=current)
def previous_attempt_proofs(directory,label,lookup):
    directory=pathlib.Path(directory);files=[]
    for name in (label+'_COLD_START.json',label+'_COLD_LAUNCH.json'):
        p=directory/name
        if p.exists():files.append(p)
    base=directory/(label+'_COLD_ATTEMPTS')
    if base.exists():
        files.extend(base.glob('*/START.json'));files.extend(base.glob('*/LAUNCH.json'))
    proofs=[]
    for p in files:
        old=read(p);old=old.get('identity',old);proof=inspect_identity(old,lookup);proof['receipt_path']=str(p);proofs.append(proof)
        if not proof['exited']:raise RuntimeError('Live prior cold attempt rejected: '+str(p))
    return proofs
def new_attempt(directory,label,lookup,parent_identity):
    directory=pathlib.Path(directory);proofs=previous_attempt_proofs(directory,label,lookup)
    base=directory/(label+'_COLD_ATTEMPTS');base.mkdir(exist_ok=True)
    p=base/('attempt_'+uuid.uuid4().hex);p.mkdir()
    orphan=directory/(label+'_FRESH.npy');receipt=directory/(label+'_COLD_RECEIPT.json')
    # Preserve legacy bytes at their original location. An orphan is copied,
    # never treated as a success or substituted for an independent reload.
    orphan_copy=None
    if orphan.exists() and not receipt.exists():
        orphan_copy=p/'LEGACY_ORPHAN_FRESH.npy';orphan_copy.write_bytes(orphan.read_bytes())
    write_exclusive(p/'INTENT.json',dict(attempt_id=p.name,parent_identity=parent_identity,previous_exit_proofs=proofs,legacy_orphan_copy=None if orphan_copy is None else str(orphan_copy),new_fit_calls=0,independent_targetfree_reload_required=True))
    return p
def archive_lock(lock,history,kind):
    history.mkdir(exist_ok=True);target=history/(kind+'_'+uuid.uuid4().hex+'.json');os.replace(lock,target);return target
def acquire_lock(home,identity,lookup):
    with ownership_mutex(home):return _acquire_lock(home,identity,lookup)
def _acquire_lock(home,identity,lookup):
    home=pathlib.Path(home);lock=home/'COLD_RESOURCE_LOCK.json';history=home/'COLD_LOCK_HISTORY';stale_proof=None
    if lock.exists():
        old=read(lock);previous=old.get('identity',old);stale_proof=inspect_identity(previous,lookup)
        if not stale_proof['exited']:raise RuntimeError('Live owned cold lock rejected')
        archived=archive_lock(lock,history,'stale');write_exclusive(history/(archived.stem+'_EXIT_PROOF.json'),stale_proof)
    token=uuid.uuid4().hex;write_exclusive(lock,dict(token=token,identity=identity,stale_exit_proof=stale_proof))
    return token
def release_lock(home,token):
    with ownership_mutex(home):return _release_lock(home,token)
def _release_lock(home,token):
    home=pathlib.Path(home);lock=home/'COLD_RESOURCE_LOCK.json'
    if not lock.exists() or read(lock).get('token')!=token:raise ValueError('Lock ownership drift; refuse removal')
    return archive_lock(lock,home/'COLD_LOCK_HISTORY','released')

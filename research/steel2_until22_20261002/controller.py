"""Owned CPU/RAM-aware execution until a finite handoff checkpoint.

Only local frozen jobs execute here. This process neither contacts model APIs
nor invents new proposals. Codex designs proposals during half-hour reviews.
"""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os,subprocess,time
import psutil

ROOT=Path(__file__).resolve().parent
PYTHON=r'D:\python\python.exe'

def read(p,default=None):
    try:return json.loads(Path(p).read_text('utf-8'))
    except FileNotFoundError:return default
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix(p.suffix+'.'+str(os.getpid())+'.partial')
    temp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8');os.replace(temp,p)
def now():return datetime.now(timezone.utc).isoformat()
def owned_alive(identity):
    if not identity:return False
    try:
        p=psutil.Process(identity['pid']); cmd=' '.join(p.cmdline())
        return abs(p.create_time()-identity['create_time'])<.5 and p.exe().casefold()==PYTHON.casefold() and identity['marker'] in cmd
    except (psutil.Error,KeyError,TypeError):return False
def deadline():return datetime.fromisoformat(read(ROOT/'SETTINGS.json')['dispatch_deadline_utc'])
def snapshot():
    jobs=[read(p) for p in sorted((ROOT/'jobs').glob('*.json'))]
    states={j['job_id']:read(ROOT/'status'/(j['job_id']+'.json'),dict(status='queued')) for j in jobs}
    reviewed=set(read(ROOT/'reviewed_jobs.json',[]))
    results=[p.stem for p in sorted((ROOT/'results').glob('*.json'))]
    value=dict(time=now(),root=str(ROOT),controller_alive=owned_alive(read(ROOT/'controller.json')),
        counts={key:sum(s['status']==key for s in states.values()) for key in ('queued','running','completed','failed','cancelled')},
        active=[dict(job_id=key,**state,process_verified_alive=owned_alive(state)) for key,state in states.items() if state['status']=='running'],
        completed_results=len(results),unreviewed_results=[key for key in results if key not in reviewed],
        reviewed_count=len(reviewed),resources=read(ROOT/'RESOURCES.json'),closed=(ROOT/'SESSION_CLOSED.json').exists())
    save(ROOT/'SNAPSHOT.json',value);return value

def run():
    if owned_alive(read(ROOT/'controller.json')):raise RuntimeError('Owned controller already alive; no duplicate')
    if (ROOT/'SESSION_CLOSED.json').exists():raise RuntimeError('Session closed; do not relaunch')
    if datetime.now(timezone.utc)>=deadline():raise RuntimeError('Dispatch authorization expired')
    for name in ('logs','status','results','artifacts'):(ROOT/name).mkdir(exist_ok=True)
    lock=ROOT/'controller.lock'
    if lock.exists():
        if owned_alive(read(lock)):raise RuntimeError('Live owned lock')
        lock.unlink()
    identity=dict(pid=os.getpid(),create_time=psutil.Process().create_time(),marker=str(ROOT/'runner.py'),exe=PYTHON,started_at=now())
    with lock.open('x',encoding='utf-8') as f:json.dump(identity,f)
    save(ROOT/'controller.json',identity)
    try:
        active={}
        for p in (ROOT/'status').glob('*.json'):
            s=read(p)
            if s.get('status')=='running':
                if owned_alive(s):active[p.stem]=s
                else:save(p,{**s,'status':'completed' if (ROOT/'artifacts'/p.stem/'DONE.json').exists() else 'failed','recovered_at':now()})
        while True:
            for key,s in list(active.items()):
                if owned_alive(s):continue
                save(ROOT/'status'/(key+'.json'),{**s,'status':'completed' if (ROOT/'artifacts'/key/'DONE.json').exists() else 'failed','finished_at':now()})
                del active[key]
            jobs=[read(p) for p in (ROOT/'jobs').glob('*.json') if not (ROOT/'status'/p.name).exists()]
            jobs.sort(key=lambda j:j['order'])
            expired=datetime.now(timezone.utc)>=deadline()
            # Deadline prevents starts. Active work finishes its frozen epochs;
            # no kill/terminate is ever directed at any other AI process.
            if expired or (ROOT/'STOP').exists():
                for j in jobs:save(ROOT/'status'/(j['job_id']+'.json'),dict(status='cancelled',reason='checkpoint or explicit owned stop'))
                jobs=[]
            available=psutil.virtual_memory().available/2**30
            cores=psutil.cpu_count() or 1;usage=psutil.cpu_percent(.25)*cores/100
            rss=[]; reserved_future=0.
            profiles=read(ROOT/'SETTINGS.json').get('worker_memory_estimates_gb',{})
            for state in active.values():
                try:
                    used=psutil.Process(state['pid']).memory_info().rss/2**30;rss.append(used)
                    reserved_future+=max(0.,float(profiles.get(state.get('module'),.85))-used)
                except psutil.Error:pass
            estimate=max(.85,max(rss,default=0)*1.8)
            external=max(0.,usage-len(active))
            cpu_slots=max(0,int(cores-external-len(active)-2))
            projected_available=available-reserved_future
            memory_slots=max(0,int((projected_available-5.)/estimate))
            slots=min(cpu_slots,memory_slots)
            save(ROOT/'RESOURCES.json',dict(time=now(),available_gb=available,reserve_gb=5.,worker_estimate_gb=estimate,
                 observed_external_cpu_cores=external,active=len(active),new_slots=slots,worker_threads=1,
                 reserved_future_gb=reserved_future,projected_available_gb=projected_available,
                 policy='Use observed free resources; never stop or alter foreign jobs'))
            for j in jobs[:slots]:
                requirement=max(estimate,float(profiles.get(j['module'],.85)))
                if min(projected_available,psutil.virtual_memory().available/2**30-reserved_future)<5.+requirement:break
                path=ROOT/'jobs'/(j['job_id']+'.json');worker=Path(j['source_directory'])/'experiment_worker.py'
                if Path(j['root']).resolve()!=ROOT:raise ValueError('Job outside owned root')
                if not worker.resolve().is_relative_to(ROOT/'snapshots'):raise ValueError('Worker outside owned frozen sources')
                env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
                with (ROOT/'logs'/(j['job_id']+'.log')).open('ab') as h:
                    p=subprocess.Popen([PYTHON,'-X','utf8','-B',str(worker),'--job',str(path)],cwd=ROOT,env=env,
                        stdin=subprocess.DEVNULL,stdout=h,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                state=dict(status='running',pid=p.pid,create_time=psutil.Process(p.pid).create_time(),exe=PYTHON,marker=str(path),started_at=now(),module=j['module'])
                active[j['job_id']]=state;save(ROOT/'status'/(j['job_id']+'.json'),state)
                projected_available-=requirement
            if expired and not active:
                save(ROOT/'SESSION_CLOSED.json',dict(time=now(),reason='authorized checkpoint reached and own active jobs drained'))
                break
            save(ROOT/'EXECUTOR_STATE.json',dict(time=now(),state='training' if active else 'idle_awaiting_Codex_proposal',
                                                pending=len(jobs),active=len(active),automatic_hypothesis_generation=False))
            time.sleep(8)
    finally:
        if lock.exists() and read(lock,{}).get('pid')==os.getpid():lock.unlink()

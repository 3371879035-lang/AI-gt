"""Isolated finite CPU executor. Resource-gated and exact process identity checked."""
from pathlib import Path
from datetime import datetime, timezone
import json,os,subprocess,time
import psutil
from research_policy import summarize,rank_jobs,replay

ROOT=Path(__file__).resolve().parent
PYTHON=r'D:\python\python.exe'
def now(): return datetime.now(timezone.utc).isoformat()
def read(p,default=None):
    try:return json.loads(Path(p).read_text('utf-8'))
    except FileNotFoundError:return default
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.'+str(os.getpid())+'.partial')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8');os.replace(tmp,p)
def identity(pid,cmdline):
    p=psutil.Process(pid)
    return dict(pid=pid,create_time=p.create_time(),exe=p.exe(),cmdline=list(cmdline))
def owned_alive(v):
    if not v:return False
    try:
        p=psutil.Process(v['pid'])
        return (abs(p.create_time()-v['create_time'])<.5 and p.exe().casefold()==PYTHON.casefold()
            and [str(x).casefold() for x in p.cmdline()]==[str(x).casefold() for x in v['cmdline']])
    except (psutil.Error,KeyError,TypeError):return False
def snapshot():
    jobs=[read(p) for p in sorted((ROOT/'jobs').glob('*.json'))]
    states={j['job_id']:read(ROOT/'status'/(j['job_id']+'.json'),{'status':'queued'}) for j in jobs}
    reviewed=set(read(ROOT/'reviewed_jobs.json',[]));results=[p.stem for p in sorted((ROOT/'results').glob('*.json'))]
    s=dict(time=now(),root=str(ROOT),controller_alive=owned_alive(read(ROOT/'controller.json')),
        counts={k:sum(v['status']==k for v in states.values()) for k in ('queued','running','completed','failed','cancelled')},
        active=[dict(job_id=k,**v,process_verified_alive=owned_alive(v)) for k,v in states.items() if v['status']=='running'],
        unreviewed_results=[k for k in results if k not in reviewed],completed_results=len(results),reviewed_count=len(reviewed),
        resources=read(ROOT/'RESOURCES.json'),policy=summarize(ROOT),closed=(ROOT/'SESSION_CLOSED.json').exists())
    save(ROOT/'SNAPSHOT.json',s);return s
def capacity(available,usage,cores,active_count,reserved_future,estimate,reserve=5,cpu_reserve=2):
    cpu=max(0,int(cores-usage-cpu_reserve))
    memory=max(0,int((available-reserved_future-reserve)/estimate))
    return min(cpu,memory)
def run():
    settings=read(ROOT/'SETTINGS.json');deadline=datetime.fromisoformat(settings['dispatch_deadline_utc'])
    if owned_alive(read(ROOT/'controller.json')):raise RuntimeError('Own controller already alive')
    if (ROOT/'SESSION_CLOSED.json').exists() or datetime.now(timezone.utc)>=deadline:raise RuntimeError('Authorization expired or closed')
    for name in ('logs','status','results','artifacts'):(ROOT/name).mkdir(exist_ok=True)
    lock=ROOT/'controller.lock'
    if lock.exists():
        if owned_alive(read(lock)):raise RuntimeError('Own live lock; no duplicate')
        lock.unlink()
    own=identity(os.getpid(),psutil.Process().cmdline());own['started_at']=now()
    with lock.open('x',encoding='utf-8') as f:json.dump(own,f)
    save(ROOT/'controller.json',own)
    active={};launches=read(ROOT/'DISPATCH_LEDGER.json',[])
    try:
        for p in (ROOT/'status').glob('*.json'):
            s=read(p)
            if s.get('status')=='running':
                if owned_alive(s):active[p.stem]=s
                else:save(p,{**s,'status':'completed' if (ROOT/'artifacts'/p.stem/'DONE.json').exists() else 'failed','recovered_at':now()})
        while True:
            for key,s in list(active.items()):
                if owned_alive(s):continue
                success=(ROOT/'artifacts'/key/'DONE.json').exists()
                save(ROOT/'status'/(key+'.json'),{**s,'status':'completed' if success else 'failed','finished_at':now()})
                del active[key]
            jobs=[read(p) for p in (ROOT/'jobs').glob('*.json') if not (ROOT/'status'/p.name).exists()]
            expired=datetime.now(timezone.utc)>=deadline;stopping=(ROOT/'STOP').exists()
            if expired or stopping:
                for j in jobs:save(ROOT/'status'/(j['job_id']+'.json'),dict(status='cancelled',reason='owned authorization boundary'))
                jobs=[]
            policy=summarize(ROOT);ranked=rank_jobs(jobs,policy,launches)
            profiles=settings.get('worker_memory_estimates_gb',{});rss=[];future=0
            for s in active.values():
                try:
                    used=psutil.Process(s['pid']).memory_info().rss/2**30;rss.append(used)
                    future+=max(0,float(profiles.get(s['module'],.9))-used)
                except psutil.Error:pass
            available=psutil.virtual_memory().available/2**30;cores=psutil.cpu_count() or 1
            usage=psutil.cpu_percent(.3)*cores/100
            estimate=max(.9,max(rss,default=0)*1.5)
            slots=capacity(available,usage,cores,len(active),future,estimate,settings['memory_reserve_gb'],settings['cpu_reserve_cores'])
            save(ROOT/'RESOURCES.json',dict(time=now(),available_gb=available,reserve_gb=settings['memory_reserve_gb'],
                observed_total_cpu_cores=usage,logical_cores=cores,active=len(active),new_slots=slots,
                worker_estimate_gb=estimate,reserved_future_gb=future,worker_threads=1,
                foreign_processes_untouched=True,policy='Use available resources; never stop or alter other AI tasks'))
            projected=available-future
            for j in ranked:
                if slots<=0:break
                requirement=max(estimate,float(profiles.get(j['module'],.9)))
                if min(projected,psutil.virtual_memory().available/2**30-future)<settings['memory_reserve_gb']+requirement:continue
                path=ROOT/'jobs'/(j['job_id']+'.json');worker=Path(j['source_directory'])/'experiment_worker.py'
                if Path(j['root']).resolve()!=ROOT or not worker.resolve().is_relative_to(ROOT/'snapshots'):raise ValueError('Escaped owned root')
                cmd=[PYTHON,'-X','utf8','-B',str(worker),'--job',str(path)]
                env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
                with (ROOT/'logs'/(j['job_id']+'.log')).open('ab') as h:
                    p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=h,stderr=subprocess.STDOUT,
                        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                s=dict(status='running',**identity(p.pid,cmd),started_at=now(),module=j['module'])
                active[j['job_id']]=s;save(ROOT/'status'/(j['job_id']+'.json'),s)
                launches.append(dict(job_id=j['job_id'],family=j['family'],stage=j['stage'],source_hash=j['source_hash'],
                    research_parent=j.get('research_parent'),started_at=now(),known_reviews=len(read(ROOT/'REVIEW_LEDGER.json',[]))))
                save(ROOT/'DISPATCH_LEDGER.json',launches);projected-=requirement;slots-=1
            save(ROOT/'POLICY_REPLAY.json',replay(ROOT))
            save(ROOT/'EXECUTOR_STATE.json',dict(time=now(),state='training' if active else ('resource_wait' if jobs else 'awaiting_Codex_feedback'),
                pending=len(jobs),eligible=len(ranked),active=len(active),automatic_hypothesis_generation=False))
            if (expired or stopping) and not active:
                save(ROOT/'SESSION_CLOSED.json',dict(time=now(),reason='owned starts stopped; active jobs drained'));break
            time.sleep(12)
    finally:
        if lock.exists() and read(lock,{}).get('pid')==os.getpid():lock.unlink()

"""Execute one finite frozen batch; does not invent hypotheses or auto-repeat it."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,os,subprocess,time
import psutil

ROOT=Path(__file__).resolve().parent
PYTHON=r'D:\python\python.exe'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path,default=None):
    try:return json.loads(Path(path).read_text('utf-8'))
    except FileNotFoundError:return default
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.'+str(os.getpid())+'.partial')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8');os.replace(temp,path)
def now():return datetime.now(timezone.utc).isoformat()
def alive(identity):
    try:
        p=psutil.Process(identity['pid'])
        return abs(p.create_time()-identity['create_time'])<.5 and p.exe().lower()==PYTHON.lower() and identity['marker'] in ' '.join(p.cmdline())
    except (psutil.Error,KeyError,TypeError):return False

def snapshot():
    jobs=[read(p) for p in sorted((ROOT/'jobs').glob('*.json'))]
    statuses={j['job_id']:read(ROOT/'status'/(j['job_id']+'.json'),{'status':'queued'}) for j in jobs}
    result=dict(time=now(),controller_alive=alive(read(ROOT/'controller.json')),counts={key:sum(s['status']==key for s in statuses.values()) for key in ('queued','running','completed','failed','cancelled')},
        running=[dict(job_id=k,**s,process_alive=alive(s)) for k,s in statuses.items() if s['status']=='running'],
        memory_available_gb=psutil.virtual_memory().available/2**30,closed=(ROOT/'BATCH_CLOSED.json').exists())
    save(ROOT/'SNAPSHOT.json',result);return result

def run():
    if alive(read(ROOT/'controller.json')):raise RuntimeError('Existing owned controller is live')
    if (ROOT/'BATCH_CLOSED.json').exists():raise RuntimeError('Finite batch already completed; design a new batch explicitly')
    for directory in ('logs','status','results','artifacts'):(ROOT/directory).mkdir(exist_ok=True)
    lock=ROOT/'controller.lock'
    if lock.exists():
        if alive(read(lock)):raise RuntimeError('Live controller lock')
        lock.unlink()
    identity=dict(pid=os.getpid(),create_time=psutil.Process().create_time(),marker=str(ROOT/'batch_controller.py'),started_at=now())
    with lock.open('x',encoding='utf-8') as handle:json.dump(identity,handle)
    save(ROOT/'controller.json',identity)
    try:
        active={}
        # Recover only this finite batch's own workers after a controller exit.
        for path in (ROOT/'status').glob('*.json'):
            state=read(path)
            if state.get('status')=='running':
                if alive(state):active[path.stem]=state
                else:save(path,{**state,'status':'completed' if (ROOT/'artifacts'/path.stem/'DONE.json').exists() else 'failed','recovered_at':now()})
        while True:
            for key,state in list(active.items()):
                if alive(state):continue
                done=read(ROOT/'artifacts'/key/'DONE.json')
                save(ROOT/'status'/(key+'.json'),{**state,'status':'completed' if done else 'failed','finished_at':now()});del active[key]
            jobs=[read(p) for p in (ROOT/'jobs').glob('*.json') if not (ROOT/'status'/p.name).exists()]
            jobs.sort(key=lambda j:j['order'])
            if (ROOT/'STOP').exists():
                for job in jobs:save(ROOT/'status'/(job['job_id']+'.json'),dict(status='cancelled',reason='explicit stop'))
                jobs=[]
            available=psutil.virtual_memory().available/2**30
            cpu_count=psutil.cpu_count() or 1;cpu_percent=psutil.cpu_percent(.2)
            rss=[]
            for state in active.values():
                try:rss.append(psutil.Process(state['pid']).memory_info().rss/2**30)
                except psutil.Error:pass
            estimate=max(1.75,max(rss,default=0)*1.6)
            external_cores=max(0.,cpu_percent*cpu_count/100-len(active))
            additional_cpu=max(0,int(cpu_count-external_cores-len(active)-2))
            additional_memory=max(0,int((available-5.)/estimate))
            launch_slots=min(additional_cpu,additional_memory)
            save(ROOT/'RESOURCES.json',dict(time=now(),available_gb=available,reserve_gb=5.,worker_estimate_gb=estimate,
                external_cpu_cores=external_cores,active=len(active),new_slots=launch_slots,finite_batch=True))
            for job in jobs[:launch_slots]:
                if psutil.virtual_memory().available/2**30<5.+estimate:break
                path=ROOT/'jobs'/(job['job_id']+'.json');worker=Path(job['source_directory'])/'experiment_worker.py'
                env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
                flags=getattr(subprocess,'CREATE_NO_WINDOW',0)
                with (ROOT/'logs'/(job['job_id']+'.log')).open('ab') as handle:
                    p=subprocess.Popen([PYTHON,'-X','utf8','-B',str(worker),'--job',str(path)],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=handle,stderr=subprocess.STDOUT,creationflags=flags)
                state=dict(status='running',pid=p.pid,create_time=psutil.Process(p.pid).create_time(),marker=str(path),started_at=now())
                active[job['job_id']]=state;save(ROOT/'status'/(job['job_id']+'.json'),state)
            pending=[p for p in (ROOT/'jobs').glob('*.json') if not (ROOT/'status'/p.name).exists()]
            if not active and not pending:
                save(ROOT/'BATCH_CLOSED.json',dict(time=now(),reason='finite batch drained',new_batch_not_automatically_created=True))
                break
            time.sleep(8)
    finally:
        if lock.exists() and read(lock,{}).get('pid')==os.getpid():lock.unlink()

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['run','snapshot']);a=parser.parse_args().action
    if a=='snapshot':print(json.dumps(snapshot(),ensure_ascii=False))
    else:run()

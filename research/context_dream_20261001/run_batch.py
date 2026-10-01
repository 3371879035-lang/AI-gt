"""Finite dynamic CPU/RAM job runner; does not design experiments or poll forever."""
from pathlib import Path
import argparse,json,os,subprocess,sys,time
import psutil
ROOT=Path(__file__).resolve().parent
def save(name,value):
    p=ROOT/name;t=p.with_suffix('.partial');t.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n','utf-8');os.replace(t,p)
def main(round_id):
    lock=ROOT/'RUNNER.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    active={};jobs=sorted((ROOT/'jobs').glob(round_id+'_*.json'));started=time.monotonic()
    try:
        while jobs or active:
            for name,(p,handle) in list(active.items()):
                code=p.poll()
                if code is not None:
                    handle.close();del active[name];print(json.dumps({'finished':name,'exit_code':code}),flush=True)
            if time.monotonic()-started>3600 or (ROOT/'STOP').exists():
                jobs=[]
                for p,_ in active.values():p.terminate()
            free=psutil.virtual_memory().available/2**30;cpu=psutil.cpu_percent(interval=.25)
            if jobs and free>3.5 and cpu<88 and len(active)<max(1,(psutil.cpu_count(logical=False) or 4)-2):
                jobpath=jobs.pop(0);j=json.loads(jobpath.read_text('utf-8'))
                if (ROOT/'results'/j['id']/'RESULT.json').exists() or (ROOT/'results'/j['id']/'FAILED.json').exists():continue
                handle=(ROOT/'logs'/f"{j['id']}.log").open('w',encoding='utf-8')
                p=subprocess.Popen([sys.executable,'-X','utf8','-B',str(Path(j['snapshot'])/'worker.py'),'--job',str(jobpath)],stdout=handle,stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                active[j['id']]=(p,handle);print(json.dumps({'started':j['id'],'pid':p.pid,'free_gb':free}),flush=True)
            save('LIVE.json',{'round':round_id,'running':{name:p.pid for name,(p,_) in active.items()},'queued':len(jobs),'free_gb':free,'cpu_percent':cpu,'elapsed_seconds':time.monotonic()-started})
            time.sleep(1)
        save('BATCH_DONE.json',{'round':round_id,'completed':len(list((ROOT/'results').glob(round_id+'_*/RESULT.json'))),
            'failed':len(list((ROOT/'results').glob(round_id+'_*/FAILED.json'))),'seconds':time.monotonic()-started})
    finally:
        lock.unlink(missing_ok=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--round',required=True);main(p.parse_args().round)

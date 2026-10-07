"""Finite resource-aware batch, never interferes with another session's jobs."""
import argparse,os,subprocess,sys,time,traceback
from pathlib import Path
from datetime import datetime
import psutil
from evidence import ROOT,read,write,sha,identity,alive
def batch(jobs,stage):
    active={};queue=[];peak=0;started=time.monotonic();costs=[]
    for j in jobs:
        dest=ROOT/'jobs'/stage/(j['id']+'.json')
        if dest.exists() and read(dest)!=j:raise ValueError('Immutable job changed')
        if not dest.exists():write(dest,j)
        if (Path(j['out'])/'FAILED.json').exists():raise RuntimeError('Existing failed job requires diagnosis')
        if not (Path(j['out'])/'RESULT.json').exists():queue.append((j,dest))
    try:
        while queue or active:
            for n,(p,h,r,j) in list(active.items()):
                if p.poll() is not None:
                    h.close();del active[n]
                    print('finished '+n+' exit='+str(p.returncode),flush=True)
                    if p.returncode or not (Path(j['out'])/'RESULT.json').exists():raise RuntimeError('Job failed: '+n)
            free=psutil.virtual_memory().available/2**30;cpu=psutil.cpu_percent(interval=.2)
            if queue and free>5 and cpu<88 and len(active)<max(1,(psutil.cpu_count(logical=False) or 4)-2):
                j,path=queue.pop(0);log=ROOT/'logs'/stage/(j['id']+'.log');log.parent.mkdir(parents=True,exist_ok=True);h=log.open('w',encoding='utf-8')
                p=subprocess.Popen([sys.executable,'-X','utf8','-B',str(ROOT/j['script']),'--job',str(path)],cwd=ROOT,stdout=h,stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                active[j['id']]=(p,h,identity(p.pid),j);peak=max(peak,len(active));print('started '+j['id']+' pid='+str(p.pid),flush=True)
            write(ROOT/'LIVE.json',dict(stage=stage,running={n:r for n,(_,_,r,_) in active.items()},queued=len(queue),available_gb=free,cpu_percent=cpu,peak_parallel=peak,updated_at=datetime.now().astimezone().isoformat(),seconds=time.monotonic()-started))
            if (ROOT/'STOP').exists():raise RuntimeError('Explicit session STOP')
            time.sleep(.5)
        return dict(stage=stage,jobs=len(jobs),seconds=time.monotonic()-started,peak_parallel=peak)
    finally:
        for p,h,r,j in active.values():
            if p.poll() is None and alive(r):
                p.terminate()
                try:p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    if alive(r):p.kill();p.wait(timeout=5)
            h.close()
        write(ROOT/'LIVE.json',dict(stage=stage,running={},queued=0,batch_exited=True,updated_at=datetime.now().astimezone().isoformat()))
def run(stage):
    fd=os.open(ROOT/'DRIVER.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    write(ROOT/'DRIVER.json',dict(identity=identity(os.getpid()),stage=stage,started_at=datetime.now().astimezone().isoformat()))
    try:
        jobs=read(ROOT/'SESSION.json')['teacher_jobs'] if stage=='teachers' else read(ROOT/'HEAD_JOBS.json')
        runtime=batch(jobs,stage);write(ROOT/(stage.upper()+'_BATCH_COMPLETED.json'),runtime)
    except Exception:write(ROOT/(stage.upper()+'_DRIVER_FAILED.json'),dict(traceback=traceback.format_exc()));raise
    finally:(ROOT/'DRIVER.lock').unlink(missing_ok=True)
def snapshot():
    driver=read(ROOT/'DRIVER.json') if (ROOT/'DRIVER.json').exists() else None
    print(__import__('json').dumps(dict(driver=driver,driver_alive=bool(driver and alive(driver['identity'])),live=read(ROOT/'LIVE.json') if (ROOT/'LIVE.json').exists() else None,
        teachers_completed=len(list((ROOT/'teachers').glob('*/RESULT.json'))),heads_completed=len(list((ROOT/'heads').glob('*/*/RESULT.json'))),failures=[str(p) for n in ('teachers','heads') for p in (ROOT/n).rglob('FAILED.json')],exports_ready=(ROOT/'DELIVERY_VERIFICATION.json').exists()),ensure_ascii=False,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['teachers','heads','snapshot']);a=p.parse_args();snapshot() if a.mode=='snapshot' else run(a.mode)

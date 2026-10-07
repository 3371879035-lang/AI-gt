"""Bounded candidate rebuild, not an extension of the stopped research daemon."""
from pathlib import Path
import json,subprocess,os,time,psutil
ROOT=Path(__file__).resolve().parent
PY=Path(r'D:\python\python.exe')
def main():
    jobs=json.loads((ROOT/'FROZEN_SELECTION.json').read_text('utf-8'))['jobs'];pending=[j for j in jobs if not (ROOT/'fit_reports'/f'{j["id"]}.json').exists()]
    running={};failures=[];events=[];(ROOT/'logs').mkdir(exist_ok=True)
    started=time.monotonic();maximum_seen=0
    while pending or running:
        for jid,(p,f) in list(running.items()):
            if p.poll() is None:continue
            f.close();del running[jid]
            if p.returncode:failures.append(jid)
            print(f'FINISHED {jid} exit={p.returncode}',flush=True)
        available=psutil.virtual_memory().available/2**30
        # Training jobs use one CPU thread; reserve4GiB for the user and OS.
        slots=min(psutil.cpu_count(logical=False) or 2,max(1,len(running)+int(max(0,available-4)/1.1)))
        while pending and len(running)<slots and psutil.virtual_memory().available/2**30>5.2:
            j=pending.pop(0);log=(ROOT/'logs'/f'{j["id"]}.log').open('wb')
            env=os.environ.copy();env['PYTHONHASHSEED']='0'
            for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):env[k]='1'
            p=subprocess.Popen([str(PY),'-X','utf8','-B',str(ROOT/'fit_member.py'),str(ROOT/'jobs'/f'{j["id"]}.json')],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
            running[j['id']]=(p,log);maximum_seen=max(maximum_seen,len(running));events.append({'job':j['id'],'pid':p.pid,'available_memory_gb':available})
            print(f'STARTED {j["id"]} active={len(running)}',flush=True);time.sleep(.3)
        if time.monotonic()-started>2400:
            for p,f in running.values():p.terminate();f.close()
            raise TimeoutError('Bounded candidate rebuild exceeded40min')
        if running:time.sleep(3)
        elif pending:raise RuntimeError('Insufficient memory to start the remaining candidate fits')
    report={'jobs':len(jobs),'failures':failures,'maximum_concurrency':maximum_seen,'seconds':time.monotonic()-started,'events':events,'torch_rng_shared_across_models':False}
    (ROOT/'REFIT_EXECUTION.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='events'}),flush=True)
    if failures:raise RuntimeError(f'Failed jobs:{failures}')

if __name__=='__main__':main()

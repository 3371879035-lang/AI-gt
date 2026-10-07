import json, os, subprocess, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
jobs = json.loads(Path(r'D:\AI+钢铁\work\repro\joblist_stage.json').read_text(encoding='utf-8'))
todo=[]
for j in jobs:
    p = Path(j['out'])
    if not p.exists(): todo.append(j); continue
    try: d = json.loads(p.read_text(encoding='utf-8'))
    except Exception: d = {}
    if d.get('status')!='completed':
        import shutil; shutil.rmtree(p.parent, ignore_errors=True); todo.append(j)
print('to rerun =', len(todo), flush=True)
LOGS = Path(r'D:\AI+钢铁\work\repro\logs_rerun'); LOGS.mkdir(parents=True, exist_ok=True)
env=dict(os.environ)
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): env[k]='1'
env['PYTHONUTF8']='1'; env['PYTHONIOENCODING']='utf-8'
import threading; lock=threading.Lock(); st=dict(ok=0,fail=0,t0=time.time())
def run(j):
    log = LOGS/(j['round']+'__'+j['fold']+'__'+j['job']+'.log')
    try:
        with open(log,'wb') as fh:
            p=subprocess.run(j['cmd'], cwd=j['cwd'], env=env, stdin=subprocess.DEVNULL,
                             stdout=fh, stderr=subprocess.STDOUT, timeout=2400)
        rc=p.returncode
    except Exception as e: rc='exc'
    with lock:
        st['ok']+= (rc==0); st['fail']+= (rc!=0)
        print('  %-30s %-8s %-34s rc=%s' % (j['round'][-28:],j['fold'],j['job'],rc), flush=True)
with ThreadPoolExecutor(max_workers=8) as ex: list(ex.map(run,todo))
print('RERUN ok=%d fail=%d %.0fs' % (st['ok'],st['fail'],time.time()-st['t0']), flush=True)

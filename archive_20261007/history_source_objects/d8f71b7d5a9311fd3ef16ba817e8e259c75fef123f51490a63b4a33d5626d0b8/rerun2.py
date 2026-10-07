import json, os, subprocess, time, threading, shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
jobs = json.loads(Path(r'D:\AI+钢铁\work\repro\joblist_stage2.json').read_text(encoding='utf-8'))
todo=[]
for j in jobs:
    p=Path(j['out'])
    if p.exists():
        try: d=json.loads(p.read_text(encoding='utf-8'))
        except Exception: d={}
        if d.get('status')=='completed': continue
        shutil.rmtree(p.parent, ignore_errors=True)
    todo.append(j)
print('stage2 rerun =', len(todo), flush=True)
env=dict(os.environ)
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): env[k]='1'
env['PYTHONUTF8']='1'; env['PYTHONIOENCODING']='utf-8'
st=dict(ok=0,fail=0); lock=threading.Lock()
def run(j):
    try:
        with open(Path(r'D:\AI+钢铁\work\repro\logs_stage2')/(j['round']+'__'+j['fold']+'__'+j['job']+'.log'),'wb') as fh:
            p=subprocess.run(j['cmd'], cwd=j['cwd'], env=env, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT, timeout=3000)
        rc=p.returncode
    except Exception: rc='exc'
    with lock:
        st['ok']+= (rc==0); st['fail']+= (rc!=0); print('  %-42s %-6s %-28s rc=%s'%(j['round'][-40:],j['fold'],j['job'],rc), flush=True)
with ThreadPoolExecutor(max_workers=8) as ex: list(ex.map(run,todo))
print('RERUN2 ok=%d fail=%d'%(st['ok'],st['fail']), flush=True)

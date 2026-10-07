import json, os, subprocess, time, threading, shutil, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
jobs=[]
for f in (r'D:\AI+钢铁\work\repro\joblist_stage.json', r'D:\AI+钢铁\work\repro\joblist_stage2.json'):
    jobs += json.loads(Path(f).read_text(encoding='utf-8'))
todo=[]
for j in jobs:
    if j['job']=='tensor_smooth_absolute_s260928': continue
    if j['round'].endswith('r19_oof_mix'): continue
    p=Path(j['out'])
    if p.exists():
        try: d=json.loads(p.read_text(encoding='utf-8'))
        except Exception: d={}
        if d.get('status')=='completed': continue
        shutil.rmtree(p.parent, ignore_errors=True)
    todo.append(j)
MAXW=int(sys.argv[1]) if len(sys.argv)>1 else 12
print('RETRY3 jobs=%d workers=%d' % (len(todo),MAXW), flush=True)
env=dict(os.environ)
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): env[k]='1'
env['PYTHONUTF8']='1'; env['PYTHONIOENCODING']='utf-8'
st=dict(ok=0,fail=0,t0=time.time()); lock=threading.Lock()
def run(j):
    t0=time.time()
    lp = Path(r'D:\AI+钢铁\work\repro\logs_retry')/(j['round']+'__'+j['fold']+'__'+j['job']+'.log')
    try:
        with open(lp,'wb') as fh:
            p=subprocess.run(j['cmd'], cwd=j['cwd'], env=env, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT, timeout=3000)
        rc=p.returncode
    except Exception: rc='exc'
    with lock:
        st['ok']+= (rc==0); st['fail']+= (rc!=0)
        print('[%d/%d] ok=%d fail=%d %.0fs last %.0fs %s|%s|%s rc=%s' % (st['ok']+st['fail'],len(todo),st['ok'],st['fail'],
              time.time()-st['t0'], time.time()-t0, j['round'][-26:],j['fold'],j['job'],rc), flush=True)
with ThreadPoolExecutor(max_workers=MAXW) as ex: list(ex.map(run,todo))
print('RETRY3 DONE ok=%d fail=%d %.0fs' % (st['ok'],st['fail'],time.time()-st['t0']), flush=True)

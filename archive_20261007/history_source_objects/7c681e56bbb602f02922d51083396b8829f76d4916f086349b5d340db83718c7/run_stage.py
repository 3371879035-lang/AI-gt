import json, os, subprocess, sys, time, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
LOGS = Path(r'D:\AI+钢铁\work\repro\logs_stage'); LOGS.mkdir(parents=True, exist_ok=True)
jobs = json.loads(Path(r'D:\AI+钢铁\work\repro\joblist_stage.json').read_text(encoding='utf-8'))
MAXW = int(sys.argv[1]) if len(sys.argv)>1 else 8
env = dict(os.environ)
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    env[k]='1'
env['PYTHONUTF8']='1'; env['PYTHONIOENCODING']='utf-8'
state = dict(done=0, ok=0, fail=0, t0=time.time()); lock=threading.Lock()
def run(j):
    log = LOGS/(j['round']+'__'+j['fold']+'__'+j['job']+'.log')
    if Path(j['out']).exists():
        with lock: state['done']+=1; state['ok']+=1
        return
    t0=time.time(); rc=None
    try:
        with open(log,'wb') as fh:
            p = subprocess.run(j['cmd'], cwd=j['cwd'], env=env, stdin=subprocess.DEVNULL,
                               stdout=fh, stderr=subprocess.STDOUT, timeout=2400)
        rc=p.returncode
    except subprocess.TimeoutExpired: rc='timeout'
    except Exception as e: rc='exc:'+repr(e)
    with lock:
        state['done']+=1
        state['ok'] += (rc==0); state['fail'] += (rc!=0)
        if state['done']%25==0 or rc!=0:
            print('[%d/%d] ok=%d fail=%d %.0fs  last %.0fs %s|%s|%s rc=%s' % (
                state['done'],len(jobs),state['ok'],state['fail'],time.time()-state['t0'],
                time.time()-t0,j['round'][-22:],j['fold'],j['job'],rc), flush=True)
print('LAUNCH jobs=%d workers=%d' % (len(jobs),MAXW), flush=True)
with ThreadPoolExecutor(max_workers=MAXW) as ex: list(ex.map(run, jobs))
print('FINISHED done=%d ok=%d fail=%d %.1fs' % (state['done'],state['ok'],state['fail'],time.time()-state['t0']), flush=True)

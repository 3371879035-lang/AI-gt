import json, os, subprocess, time, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
jobs=json.loads(Path(r'D:\AI+钢铁\work\repro\joblist_stage3.json').read_text(encoding='utf-8'))
env=dict(os.environ)
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): env[k]='1'
env['PYTHONUTF8']='1'; env['PYTHONIOENCODING']='utf-8'
LOGS=Path(r'D:\AI+钢铁\work\repro\logs_stage3'); LOGS.mkdir(exist_ok=True)
def run(j):
    lp=LOGS/(j['round']+'__'+j['job']+'.log')
    try:
        with open(lp,'wb') as fh:
            p=subprocess.run(j['cmd'],cwd=j['cwd'],env=env,stdin=subprocess.DEVNULL,stdout=fh,stderr=subprocess.STDOUT,timeout=3000)
        rc=p.returncode
    except Exception as e: rc='exc'
    print(j['round'][-24:], j['job'], 'rc=',rc, flush=True)
with ThreadPoolExecutor(max_workers=6) as ex: list(ex.map(run,jobs))
print('STAGE3 DONE', flush=True)

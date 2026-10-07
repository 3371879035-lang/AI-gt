import json, os, subprocess, shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
jobs=[j for j in json.loads(Path(r'D:\AI+钢铁\work\repro\joblist_stage2.json').read_text(encoding='utf-8'))
      if j['round'].endswith('r20_mechanisms') and j['job']=='iron_oof5' and Path(j['orig']).exists()]
print('r20 iron_oof5 jobs =', len(jobs))
for j in jobs: shutil.rmtree(Path(j['out']).parent, ignore_errors=True)
env=dict(os.environ)
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): env[k]='1'
env['PYTHONUTF8']='1'
def run(j):
    lp=Path(r'D:\AI+钢铁\work\repro\logs_retry')/(j['round']+'__'+j['fold']+'__'+j['job']+'.log')
    with open(lp,'wb') as fh:
        p=subprocess.run(j['cmd'], cwd=j['cwd'], env=env, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT, timeout=3000)
    print(j['fold'], 'rc=', p.returncode, flush=True)
with ThreadPoolExecutor(max_workers=2) as ex: list(ex.map(run, jobs))

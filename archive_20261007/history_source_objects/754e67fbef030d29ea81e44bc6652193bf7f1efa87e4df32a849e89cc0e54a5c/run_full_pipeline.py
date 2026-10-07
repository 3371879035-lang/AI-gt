import os, subprocess, sys, time
from pathlib import Path
REPO = Path(r'D:\AI+钢铁\repro_repo'); ROOT = REPO/'work/repro_all_20260928'
env = dict(os.environ)
env.update({'AI_GT_REPO': str(REPO), 'AI_GT_REPRO_OUT': str(ROOT/'local_runs'),
            'REPRO_WORKERS': '8', 'REPRO_SHARDS': '1', 'REPRO_SHARD': '0',
            'PYTHONUTF8': '1', 'PYTHONIOENCODING': 'utf-8'})
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): env[k]='1'
for action in ('caches','ordinary','dependent','summarize'):
    t0=time.time()
    p = subprocess.run([sys.executable,'-X','utf8','-B',str(ROOT/'driver.py'),action], cwd=str(ROOT), env=env)
    print(action, 'rc=', p.returncode, 'seconds=%.0f'%(time.time()-t0), flush=True)
print('PIPELINE DONE', flush=True)

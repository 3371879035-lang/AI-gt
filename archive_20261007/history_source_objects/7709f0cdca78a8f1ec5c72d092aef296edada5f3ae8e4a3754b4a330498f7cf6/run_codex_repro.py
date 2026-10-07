import os, subprocess, sys, time
from pathlib import Path
REPO = Path(r'D:\AI+钢铁\repro_repo')
ROOT = REPO/'work/repro_all_20260928'
env = dict(os.environ)
env['AI_GT_REPO'] = str(REPO)
env['AI_GT_REPRO_OUT'] = str(ROOT/'local_runs')
env['REPRO_WORKERS'] = '12'
env['REPRO_SHARDS'] = '1'
env['REPRO_SHARD'] = '0'
env['PYTHONUTF8'] = '1'
env['PYTHONIOENCODING'] = 'utf-8'
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    env[k] = '1'
t0 = time.time()
p = subprocess.run([sys.executable, '-X', 'utf8', '-B', str(ROOT/'driver.py'), 'ordinary'],
                   cwd=str(ROOT), env=env)
print('ordinary rc=', p.returncode, 'seconds=%.0f' % (time.time()-t0), flush=True)
p2 = subprocess.run([sys.executable, '-X', 'utf8', '-B', str(ROOT/'driver.py'), 'summarize'],
                    cwd=str(ROOT), env=env)
print('summarize rc=', p2.returncode, flush=True)


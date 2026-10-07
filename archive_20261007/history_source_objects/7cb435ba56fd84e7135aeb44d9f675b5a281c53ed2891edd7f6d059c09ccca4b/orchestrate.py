import json, os, subprocess, sys, time, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

W = Path(r'C:\Users\huani\.codex\worktrees\duration-ordinal\AI+钢铁\work')
SCRATCH = W.parent/'_repro'
LOGS = Path(r'D:\AI+钢铁\work\repro\logs'); LOGS.mkdir(parents=True, exist_ok=True)
PY = r'D:\python\python.exe'
MAXW = int(sys.argv[1]) if len(sys.argv)>1 else 8
ONLY = sys.argv[2] if len(sys.argv)>2 else None

rounds = [d for d in sorted(W.iterdir()) if d.is_dir() and any((d/'runs').glob('*/queue'))]
jobs = []
for rd in rounds:
    for sub in sorted((rd/'runs').iterdir()):
        if not (sub/'queue').is_dir(): continue
        for q in sorted((sub/'queue').glob('*.json')):
            orig = sub/'jobs'/q.stem/'result.json'
            if not orig.exists(): continue
            sname = rd.name
            if sname.startswith('structural_dream_'):
                script = SCRATCH/sname/'research.py'
                cmd = [PY, str(script)]
                txt = script.read_text(encoding='utf-8', errors='replace')
                if "'--fold'" in txt or '"--fold"' in txt:
                    cmd += ['--fold', sub.name]
                cmd += ['worker', str(SCRATCH/sname/'runs'/sub.name/'queue'/q.name)]
                out = SCRATCH/sname/'runs'/sub.name/'jobs'/q.stem/'result.json'
            elif sname == 'overnight_dream_20260927':
                script = SCRATCH/sname/'runner.py'
                cmd = [PY, str(script), 'worker', '--job', str(SCRATCH/sname/'runs'/sub.name/'queue'/q.name)]
                out = SCRATCH/sname/'runs'/sub.name/'jobs'/q.stem/'result.json'
            elif sname == 'agent_dream_20260927_v4':
                script = SCRATCH/sname/'size_check.py'
                cmd = [PY, str(script), 'worker', str(SCRATCH/sname/'runs'/sub.name/'queue'/q.name)]
                out = SCRATCH/sname/'runs'/sub.name/'jobs'/q.stem/'result.json'
            else:
                continue
            jobs.append(dict(round=sname, fold=sub.name, job=q.stem, cmd=cmd,
                             cwd=str(SCRATCH/sname), out=str(out), orig=str(orig)))
if ONLY:
    jobs = [j for j in jobs if ONLY in j['round']]
print('jobs=%d max_workers=%d' % (len(jobs), MAXW), flush=True)

env = dict(os.environ)
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    env[k]='1'
env['PYTHONUTF8']='1'
env['PYTHONIOENCODING']='utf-8'

lock = threading.Lock()
state = dict(done=0, ok=0, fail=0, t0=time.time())

def run(j):
    log = LOGS/(j['round']+'__'+j['fold']+'__'+j['job']+'.log')
    t0=time.time()
    if Path(j['out']).exists():
        with lock: state['done']+=1; state['ok']+=1
        return
    try:
        with open(log,'wb') as fh:
            p = subprocess.run(j['cmd'], cwd=j['cwd'], env=env, stdin=subprocess.DEVNULL,
                               stdout=fh, stderr=subprocess.STDOUT, timeout=2400)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        rc = 'timeout'
    dt=time.time()-t0
    with lock:
        state['done']+=1
        if rc==0: state['ok']+=1
        else: state['fail']+=1
        n=state['done']
        if n%25==0 or rc!=0:
            el=time.time()-state['t0']
            print('[%d/%d] ok=%d fail=%d  %.1fs elapsed  last=%.0fs %s|%s|%s rc=%s' %
                  (n,len(jobs),state['ok'],state['fail'],el,dt,j['round'][-24:],j['fold'],j['job'],rc), flush=True)

with ThreadPoolExecutor(max_workers=MAXW) as ex:
    list(ex.map(run, jobs))
print('FINISHED done=%d ok=%d fail=%d in %.1fs' % (state['done'],state['ok'],state['fail'],time.time()-state['t0']), flush=True)

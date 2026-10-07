"""Huber task-world line: train members with mode='huber' (patched copy), score them, then run the SAME
three-level + level gate via eval_newpool.py (which scores old29 + every npz in the newpool dir)."""
import os, sys, json, time, importlib.util
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, r"Z:\driver")
from _common import REPO
Z = Path("Z:/"); POOL = Z/"research"/"newpool"/"pool"; LOGF = Z/"logs"/"huber_line.out.txt"
def say(m):
    s = '[%s] %s' % (time.strftime('%H:%M:%S'), m); print(s, flush=True)
    with LOGF.open('a', encoding='utf-8') as fh: fh.write(s+'\n')
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s)
    sys.modules[n] = m; s.loader.exec_module(m); return m
D = load('distext', r"Z:\research\dist_ext\distribution_ext.py")
sys.path.insert(0, str(REPO/'work/v20y_final_20260926')); import core
frames = core.read_train(REPO/'work/v20y_final_20260926/data'); NAMES = list(core.ALL_FEATURES)
X = frames[NAMES].to_numpy(float); Y = frames[['tap_iron','tap_time_len']].to_numpy(float)
BASE = json.loads((REPO/'work/structural_dream_20260927_r03_submission/CANDIDATES.json').read_text(encoding='utf-8'))[0]['recipe']
FOLDS = {}
for f, src in (('dev0','work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json'),
               ('dev1','work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json'),
               ('dev2','work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json')):
    FOLDS[f] = json.loads((REPO/src).read_text(encoding='utf-8'))['fold']
SEEDS = [260992, 260993]
def train(tag, seed, f):
    out = POOL/('%s__%d__%s.npz' % (tag, seed, f))
    if out.exists(): return 'cached'
    cfg = dict(BASE); cfg['mode'] = 'huber'
    tr = np.asarray(FOLDS[f]['train']); va = np.asarray(FOLDS[f]['valid'])
    try:
        pred, meta = D.fit_predict(cfg, X[tr], Y[tr], X[va], seed=seed, feature_names=NAMES)
        a = np.asarray(pred); t = a[:, 1] if a.ndim > 1 and a.shape[1] > 1 else a.ravel()
        np.savez_compressed(out, time=t); return 'ok %s %d %s' % (tag, seed, f)
    except Exception as e:
        return 'FAIL %s: %s' % (tag, str(e)[:80])
if __name__ == '__main__':
    jobs = [('hub', s, f) for s in SEEDS for f in FOLDS]
    say('HUBER line: %d fits (mode=huber, seeds %s)' % (len(jobs), SEEDS))
    with ThreadPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(lambda j: train(*j), jobs))
    say('trained: ok=%d cached=%d fail=%d' % (sum(1 for r in res if r.startswith('ok')), res.count('cached'), sum(1 for r in res if r.startswith('FAIL'))))
    for r in [x for x in res if x.startswith('FAIL')][:5]: say('  ' + r)
    say('HUBER training done (eval follows via eval_newpool.py)')

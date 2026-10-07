import os, sys, json, time, importlib.util
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, r"Z:\driver")
from _common import REPO
Z = Path("Z:/"); POOL = Z/"research"/"newpool"/"pool"; LOGF = Z/"logs"/"pinball2.out.txt"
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
VAR = {'pin28': {'mode': 'aux_pinball', 'quantiles': [0.2, 0.5, 0.8], 'aux_weight': 0.2},
       'pin37': {'mode': 'aux_pinball', 'quantiles': [0.3, 0.5, 0.7], 'aux_weight': 0.3},
       'pin15': {'mode': 'aux_pinball', 'quantiles': [0.1, 0.5, 0.9], 'aux_weight': 0.5}}
def train(tag, mut, f):
    out = POOL/('%s__%d__%s.npz' % (tag, 261041, f))
    if out.exists(): return 'cached'
    cfg = dict(BASE); cfg.update(mut)
    tr = np.asarray(FOLDS[f]['train']); va = np.asarray(FOLDS[f]['valid'])
    try:
        pred, meta = D.fit_predict(cfg, X[tr], Y[tr], X[va], seed=261041, feature_names=NAMES)
        a = np.asarray(pred); t = a[:, 1] if a.ndim > 1 and a.shape[1] > 1 else a.ravel()
        np.savez_compressed(out, time=t); return 'ok %s %s' % (tag, f)
    except Exception as e:
        return 'FAIL %s %s: %s' % (tag, f, str(e)[:80])
if __name__ == '__main__':
    jobs = [(t, m, f) for t, m in VAR.items() for f in FOLDS]
    say('PINBALL line: %d fits (aux_pinball with custom quantiles)' % len(jobs))
    with ThreadPoolExecutor(max_workers=9) as ex:
        res = list(ex.map(lambda j: train(*j), jobs))
    say('done: ok=%d cached=%d fail=%d' % (sum(1 for r in res if r.startswith('ok')), res.count('cached'), sum(1 for r in res if r.startswith('FAIL'))))
    for r in [x for x in res if x.startswith('FAIL')][:5]: say('  ' + r)
    say('PINBALL done -> relay will evaluate')

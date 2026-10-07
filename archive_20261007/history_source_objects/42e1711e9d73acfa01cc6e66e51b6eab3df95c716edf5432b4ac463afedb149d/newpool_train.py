"""Train NEW neural members (real recipe, structural mutations + new seeds), then evaluate the level-neutral
augmentation old+new under the corrected three-level protocol. Gate: sel>=8/10, conf>=8/10, test>=8/10, |level|<0.01."""
import os, sys, json, time, importlib.util, itertools
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
REPO = Path(r'Z:/repro_repo'); Z = Path('Z:/'); ROOT = Z/'research'/'newpool'; POOL = ROOT/'pool'
POOL.mkdir(parents=True, exist_ok=True); LOGF = Z/'logs'/'newpool.out.txt'
def say(m):
    s = '[%s] %s' % (time.strftime('%H:%M:%S'), m); print(s, flush=True)
    with LOGF.open('a', encoding='utf-8') as fh: fh.write(s+'\n')
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s)
    sys.modules[n] = m; s.loader.exec_module(m); return m
D = load('dist', REPO/'work/structural_dream_20260927_r03_confirm/distribution.py')
sys.path.insert(0, str(REPO/'work/v20y_final_20260926')); import core
frames = core.read_train(REPO/'work/v20y_final_20260926/data')
NAMES = list(core.ALL_FEATURES)
X = frames[NAMES].to_numpy(float); Y = frames[['tap_iron','tap_time_len']].to_numpy(float)
BASE = json.loads((REPO/'work/structural_dream_20260927_r03_submission/CANDIDATES.json').read_text(encoding='utf-8'))[0]['recipe']
FOLDS = {}
for f, src in (('dev0','work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json'),
               ('dev1','work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json'),
               ('dev2','work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json')):
    FOLDS[f] = json.loads((REPO/src).read_text(encoding='utf-8'))['fold']
VAR = [('nw12', {'width': 12}), ('nw20', {'width': 20}), ('nw24', {'width': 24}),
       ('dp1', {'depth': 1}), ('dp3', {'depth': 3}), ('ax0', {'aux_weight': 0.0}), ('ax4', {'aux_weight': 0.4})]
SEEDS = [260941, 260942]
def train_one(tag, mut, seed, fold):
    out = POOL/('%s__%d__%s.npz' % (tag, seed, fold))
    if out.exists():
        with np.load(out) as z: return 'cached'
    cfg = dict(BASE); cfg.update(mut)
    tr = np.asarray(FOLDS[fold]['train']); va = np.asarray(FOLDS[fold]['valid'])
    try:
        pred, meta = D.fit_predict(cfg, X[tr], Y[tr], X[va], seed=seed, feature_names=NAMES)
        np.savez_compressed(out, time=np.asarray(pred)[:, 1] if np.asarray(pred).ndim > 1 else np.asarray(pred))
        return 'ok'
    except Exception as e:
        return 'FAIL ' + str(e)[:80]
if __name__ == '__main__':
    jobs = [(t, m, s, f) for (t, m) in VAR for s in SEEDS for f in FOLDS]
    say('NEWPOOL start: %d member-fits (%d variants x %d seeds x 3 folds)' % (len(jobs), len(VAR), len(SEEDS)))
    with ThreadPoolExecutor(max_workers=14) as ex:
        res = list(ex.map(lambda j: train_one(*j), jobs))
    say('training: ok=%d cached=%d fail=%d' % (res.count('ok'), res.count('cached'), sum(1 for r in res if r.startswith('FAIL'))))
    for r in res:
        if r.startswith('FAIL'): say('  ' + r); break
    say('NEWPOOL training done')

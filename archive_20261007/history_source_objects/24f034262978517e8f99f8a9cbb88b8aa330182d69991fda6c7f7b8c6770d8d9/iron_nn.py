"""The line that was never measured: iron members trained with the REAL neural recipe, scored by IRON WMAPE
(not by time delta), then bagged and 50%-blended with the strong iron parent (V20Y pipeline)."""
import os, sys, json, time, importlib.util
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, r"Z:\driver")
from _common import load_all, t_of, REPO
Z = Path("Z:/"); LOGF = Z/"logs"/"iron_nn.out.txt"
def say(m):
    s = '[%s] %s' % (time.strftime('%H:%M:%S'), m); print(s, flush=True)
    with LOGF.open('a', encoding='utf-8') as fh: fh.write(s+'\n')
def load_mod(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s)
    sys.modules[n] = m; s.loader.exec_module(m); return m
D = load_mod('dist', REPO/'work/structural_dream_20260927_r03_confirm/distribution.py')
sys.path.insert(0, str(REPO/'work/v20y_final_20260926')); import core
frames = core.read_train(REPO/'work/v20y_final_20260926/data'); NAMES = list(core.ALL_FEATURES)
X = frames[NAMES].to_numpy(float); Y = frames[['tap_iron','tap_time_len']].to_numpy(float)
BASE = json.loads((REPO/'work/structural_dream_20260927_r03_submission/CANDIDATES.json').read_text(encoding='utf-8'))[0]['recipe']
FOLDS = {}
for f, src in (('dev0','work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json'),
               ('dev1','work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json'),
               ('dev2','work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json')):
    FOLDS[f] = json.loads((REPO/src).read_text(encoding='utf-8'))['fold']
# strong iron parent (V20Y pipeline)
import pandas as pd, joblib
sys.path.insert(0, str(REPO/'work/v20y_final_20260926')); import v20y_model  # noqa
df = pd.read_csv(REPO/'work/v20y_final_20260926/data/train_features.csv', encoding='utf-8-sig')
sm = pd.read_csv(REPO/'work/v20y_final_20260926/data/train_samples.csv', encoding='utf-8-sig')
df = df.merge(sm[['sample_id','spout_no']], on='sample_id', how='left')
pr = np.asarray(joblib.load(REPO/'work/v20y_final_20260926/models/pipeline.joblib').predict(df))
col = 0 if np.mean(np.abs(pr[:,0]-Y[:,0])) <= np.mean(np.abs(pr[:,1]-Y[:,0])) else 1
IRON_PARENT = pr[:, col]
SEEDS = [262401, 262402, 262403]
def fit(f, seed, scope):
    tr = np.asarray(FOLDS[f]['train']); va = np.asarray(FOLDS[f]['valid'])
    out = Z/'research'/('iron_nn_cache_%s_%s_%d.npz' % (scope, f, seed))
    if out.exists():
        with np.load(out) as z: return f, seed, z['iron']
    cfg = dict(BASE); cfg['target_scope'] = scope
    try:
        pred, meta = D.fit_predict(cfg, X[tr], Y[tr], X[va], seed=seed, feature_names=NAMES)
        a = np.asarray(pred)
        if a.ndim == 2 and a.shape[1] == 2:
            i = 0 if np.mean(np.abs(a[:,0]-Y[va,0])) <= np.mean(np.abs(a[:,1]-Y[va,0])) else 1
            v = a[:, i]
        else:
            v = a.ravel()
        np.savez_compressed(out, iron=v); return f, seed, v
    except Exception as e:
        say('ERR %s %s seed=%d: %s' % (scope, f, seed, str(e)[:90])); return f, seed, None
if __name__ == '__main__':
    for scope in ('iron', 'both'):
        res = {}
        with ThreadPoolExecutor(max_workers=3) as ex:
            for f, seed, v in ex.map(lambda a: fit(a[0], a[1], scope), [(f, s) for f in FOLDS for s in SEEDS]):
                res.setdefault(f, {})[seed] = v
        say('=== scope=%s ===' % scope)
        for f in FOLDS:
            va = np.asarray(FOLDS[f]['valid']); yi = Y[va, 0]; base = IRON_PARENT[va]
            members = [v for v in res[f].values() if v is not None]
            if not members: say('%s: no members' % f); continue
            mem = np.mean(members, axis=0) if scope == 'iron' else np.mean(members, axis=0)
            wb = np.abs(yi-base).sum()/yi.sum(); wm = np.abs(yi-mem).sum()/yi.sum()
            wbl = np.abs(yi-(0.5*base+0.5*mem)).sum()/yi.sum()
            say('%s: parent %.6f | member %.6f (%+.2f%%) | 50%% blend %.6f (%+.2f%%)' % (
                f, wb, wm, (wm-wb)/wb*100, wbl, (wbl-wb)/wb*100))
    say('IRON-NN done')

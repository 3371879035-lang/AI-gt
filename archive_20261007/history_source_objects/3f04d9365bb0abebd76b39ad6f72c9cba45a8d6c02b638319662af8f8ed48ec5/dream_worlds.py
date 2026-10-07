"""DREAM-RSI (correct usage): the agent DREAMS new task-worlds from the training history, trains a member in each
world with the real recipe, then requires CROSS-WORLD consistency before the standard three-level gate + level test.
Worlds: full / bootstrap80 / spout-split / hot_air_temp-split / coal_rate-split / coke_rate-split.
No submission; local only. Log: Z:\logs\dream_worlds.out.txt"""
import os, sys, json, time, importlib.util
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, r"Z:\driver")
from _common import load_all, t_of, REPO
Z = Path("Z:/"); ROOT = Z/"research"/"dream_worlds"; POOL = ROOT/"pool"; POOL.mkdir(parents=True, exist_ok=True)
LOGF = Z/"logs"/"dream_worlds.out.txt"
def say(m):
    s = '[%s] %s' % (time.strftime('%H:%M:%S'), m); print(s, flush=True)
    with LOGF.open('a', encoding='utf-8') as fh: fh.write(s+'\n')
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s)
    sys.modules[n] = m; s.loader.exec_module(m); return m
D = load('dist', REPO/'work/structural_dream_20260927_r03_confirm/distribution.py')
sys.path.insert(0, str(REPO/'work/v20y_final_20260926')); import core
frames = core.read_train(REPO/'work/v20y_final_20260926/data'); NAMES = list(core.ALL_FEATURES)
X = frames[NAMES].to_numpy(float); Y = frames[['tap_iron','tap_time_len']].to_numpy(float)
BASE = json.loads((REPO/'work/structural_dream_20260927_r03_submission/CANDIDATES.json').read_text(encoding='utf-8'))[0]['recipe']
samples = pd.read_csv(REPO/'work/v20y_final_20260926/data/train_samples.csv', encoding='utf-8-sig')
spout = samples['spout_no'].to_numpy()
feat_names = list(frames.columns)
def col(nm): return frames[nm].to_numpy(float)
med_hot = np.median(col('hot_air_temp')); med_coal = np.median(col('coal_rate')); med_coke = np.median(col('coke_rate'))
sp_vals = sorted(pd.unique(spout))
spA = set(sp_vals[:max(1,len(sp_vals)//2)])
rng = np.random.RandomState(20260930)
boot = rng.rand(len(spout)) < 0.8
WORLDS = {
 'full': np.ones(len(spout), bool),
 'boot80': boot,
 'spoutA': np.isin(spout, list(spA)),
 'spoutB': ~np.isin(spout, list(spA)),
 'hotHigh': col('hot_air_temp') >= med_hot,
 'hotLow': col('hot_air_temp') < med_hot,
 'coalHigh': col('coal_rate') >= med_coal,
 'cokeHigh': col('coke_rate') >= med_coke,
}
FOLDS = {}
for f, src in (('dev0','work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json'),
               ('dev1','work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json'),
               ('dev2','work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json')):
    FOLDS[f] = json.loads((REPO/src).read_text(encoding='utf-8'))['fold']
SEED = 260961
def train_world(world, f):
    out = POOL/('%s__%d__%s.npz' % (world, SEED, f))
    if out.exists(): return 'cached'
    mask = WORLDS[world]
    tr = np.asarray(FOLDS[f]['train']); tr = tr[mask[tr]]
    va = np.asarray(FOLDS[f]['valid'])
    if len(tr) < 200: return 'skip %s %s (rows=%d)' % (world, f, len(tr))
    try:
        pred, meta = D.fit_predict(dict(BASE), X[tr], Y[tr], X[va], seed=SEED, feature_names=NAMES)
        a = np.asarray(pred); np.savez_compressed(out, time=a[:, 1] if a.ndim > 1 else a)
        return 'ok %s %s (rows=%d)' % (world, f, len(tr))
    except Exception as e:
        return 'FAIL %s %s: %s' % (world, f, str(e)[:70])
if __name__ == '__main__':
    jobs = [(w, f) for w in WORLDS for f in FOLDS]
    say('DREAM-RSI: %d worlds x 3 folds = %d world-members' % (len(WORLDS), len(jobs)))
    with ThreadPoolExecutor(max_workers=14) as ex:
        res = list(ex.map(lambda j: train_world(*j), jobs))
    say('trained: ok=%d cached=%d skip=%d fail=%d' % (sum(1 for r in res if r.startswith('ok')), res.count('cached'), sum(1 for r in res if r.startswith('skip')), sum(1 for r in res if r.startswith('FAIL'))))
    for r in res[:8]:
        if not r.startswith('ok'): say('  ' + r)
    say('DREAM-RSI world training done')

"""Dream-RSI world family v2: TASK-worlds (mutate the modelling task, not the data slice).
Variants: target_scope / mode / interaction_kind / backbone / quantiles+aux combos. Each trained with the real
recipe on all 3 folds (14 threads), then scored vs the six-seed parent and (if stable) level-neutral augmented."""
import os, sys, json, time, importlib.util
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, r"Z:\driver")
from _common import load_all, t_of, REPO
Z = Path("Z:/"); ROOT = Z/"research"/"task_worlds"; POOL = ROOT/"pool"; POOL.mkdir(parents=True, exist_ok=True)
LOGF = Z/"logs"/"task_worlds.out.txt"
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
FOLDS = {}
for f, src in (('dev0','work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json'),
               ('dev1','work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json'),
               ('dev2','work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json')):
    FOLDS[f] = json.loads((REPO/src).read_text(encoding='utf-8'))['fold']
SEED = 260971
q = BASE.get('quantiles')
VAR = {}
VAR['tgt_log'] = {'target_scope': 'log_time'}
VAR['tgt_ratio'] = {'target_scope': 'time_ratio'}
VAR['mode_mean'] = {'mode': 'mean_mae'}
VAR['inter_add'] = {'interaction_kind': 'additive'}
VAR['inter_prod_bb_mul'] = {'backbone': 'multiplicative'}
VAR['aux0'] = {'aux_weight': 0.0}
VAR['aux4'] = {'aux_weight': 0.4}
if isinstance(q, list) and len(q) == 3:
    VAR['q_wide'] = {'quantiles': [0.05, 0.5, 0.95]}
    VAR['q_tight'] = {'quantiles': [0.4, 0.5, 0.6]}
def train(tag, mut, f):
    out = POOL/('%s__%d__%s.npz' % (tag, SEED, f))
    if out.exists(): return 'cached'
    cfg = dict(BASE); cfg.update(mut)
    tr = np.asarray(FOLDS[f]['train']); va = np.asarray(FOLDS[f]['valid'])
    try:
        pred, meta = D.fit_predict(cfg, X[tr], Y[tr], X[va], seed=SEED, feature_names=NAMES)
        a = np.asarray(pred); np.savez_compressed(out, time=a[:, 1] if a.ndim > 1 else a)
        return 'ok %s %s' % (tag, f)
    except Exception as e:
        return 'FAIL %s %s: %s' % (tag, f, str(e)[:80])
if __name__ == '__main__':
    jobs = [(t, m, f) for t, m in VAR.items() for f in FOLDS]
    say('TASK-WORLDS v2: %d task worlds x 3 folds = %d fits' % (len(VAR), len(jobs)))
    with ThreadPoolExecutor(max_workers=14) as ex:
        res = list(ex.map(lambda j: train(*j), jobs))
    ok = sum(1 for r in res if r.startswith('ok')); fail = [r for r in res if r.startswith('FAIL')]
    say('trained: ok=%d cached=%d fail=%d' % (ok, res.count('cached'), len(fail)))
    for r in fail[:10]: say('  ' + r)
    # score each task world vs the six-seed parent
    Xa, names, Yn, parent_t, cover, folds, n = load_all()
    y = Yn[:, 1]
    B6 = [('base', s) for s in (260927,260928,260931,260932,260933,260934)]
    rep = []
    for tag in VAR:
        ds = []
        okall = True
        for f in FOLDS:
            p = POOL/('%s__%d__%s.npz' % (tag, SEED, f))
            if not p.exists(): okall = False; break
            with np.load(p) as z: a = z['time']
            va = np.asarray(FOLDS[f]['valid'])
            P = np.stack([t_of(t, s, f) for t, s in B6]).mean(0)
            ds.append(float((np.abs(y[va]-a) - np.abs(y[va]-P)).mean()))
        if okall:
            rep.append((float(np.mean(ds)), sum(1 for d in ds if d < 0), tag, ds))
            say('task-world %-18s pooled delta %+.5f s (helps %d/3)' % (tag, rep[-1][0], rep[-1][1]))
    rep.sort()
    stable = [t for pooled, h, t, ds in rep if h >= 2 and pooled < 0]
    say('stable task worlds: %s' % (stable if stable else 'NONE'))
    with (ROOT/'task_worlds_report.json').open('w', encoding='utf-8') as fh:
        json.dump([{'task': t, 'pooled': p, 'helps': h, 'per_fold': ds} for p, h, t, ds in rep], fh, indent=1)
    say('TASK-WORLDS v2 done')

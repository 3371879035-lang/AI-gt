"""Task-worlds v3: ONLY supported structural axes (target_scope x mode x interaction_kind).
18 worlds x 3 folds, trained with the real recipe (14 threads), scored vs the six-seed parent,
then cross-world stability + level-neutral three-level gate."""
import os, sys, json, time, importlib.util
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, r"Z:\driver")
from _common import load_all, t_of, REPO
Z = Path("Z:/"); ROOT = Z/"research"/"task_worlds3"; POOL = ROOT/"pool"; POOL.mkdir(parents=True, exist_ok=True)
LOGF = Z/"logs"/"task_worlds3.out.txt"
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
SEED = 260981
VAR = {}
for ts in ('time', 'both', 'iron'):
    for md in ('median_mae', 'auxiliary_quantiles'):
        for ik in ('product_augmented', 'bivariate'):
            VAR['%s_%s_%s' % (ts, md.split('_')[0], ik.split('_')[0])] = {'target_scope': ts, 'mode': md, 'interaction_kind': ik}
def train(tag, mut, f):
    out = POOL/('%s__%d__%s.npz' % (tag, SEED, f))
    if out.exists(): return 'cached'
    cfg = dict(BASE); cfg.update(mut)
    tr = np.asarray(FOLDS[f]['train']); va = np.asarray(FOLDS[f]['valid'])
    try:
        pred, meta = D.fit_predict(cfg, X[tr], Y[tr], X[va], seed=SEED, feature_names=NAMES)
        a = np.asarray(pred)
        time_col = a[:, 1] if a.ndim > 1 and a.shape[1] > 1 else a.ravel()
        np.savez_compressed(out, time=time_col)
        return 'ok %s %s' % (tag, f)
    except Exception as e:
        return 'FAIL %s %s: %s' % (tag, f, str(e)[:70])
if __name__ == '__main__':
    jobs = [(t, m, f) for t, m in VAR.items() for f in FOLDS]
    say('TASK-WORLDS v3: %d worlds x 3 folds = %d fits' % (len(VAR), len(jobs)))
    with ThreadPoolExecutor(max_workers=14) as ex:
        res = list(ex.map(lambda j: train(*j), jobs))
    say('trained: ok=%d cached=%d fail=%d' % (sum(1 for r in res if r.startswith('ok')), res.count('cached'), sum(1 for r in res if r.startswith('FAIL'))))
    for r in [x for x in res if x.startswith('FAIL')][:8]: say('  ' + r)
    Xa, names, Yn, parent_t, cover, folds, n = load_all()
    y = Yn[:, 1]
    B6 = [('base', s) for s in (260927,260928,260931,260932,260933,260934)]
    rep = []
    for tag in VAR:
        ds = []; okall = True
        for f in FOLDS:
            p = POOL/('%s__%d__%s.npz' % (tag, SEED, f))
            if not p.exists(): okall = False; break
            with np.load(p) as z: a = z['time']
            va = np.asarray(FOLDS[f]['valid'])
            P = np.stack([t_of(t, s, f) for t, s in B6]).mean(0)
            ds.append(float((np.abs(y[va]-a) - np.abs(y[va]-P)).mean()))
        if okall:
            rep.append((float(np.mean(ds)), sum(1 for d in ds if d < 0), tag, ds))
            say('world %-24s pooled %+.5f s (helps %d/3)' % (tag, rep[-1][0], rep[-1][1]))
    stable = [t for p, h, t, ds in sorted(rep) if h >= 2 and p < 0]
    say('stable worlds: %s' % (stable if stable else 'NONE'))
    json.dump([{'world': t, 'pooled': p, 'helps': h, 'per_fold': ds} for p, h, t, ds in sorted(rep)], (ROOT/'report.json').open('w', encoding='utf-8'), indent=1)
    say('TASK-WORLDS v3 done')

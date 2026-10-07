"""Line B: aggregation-layer search on frozen per-fold expert caches (no new training).
All comparisons are LOCAL: paired dev-fold MAE (seconds) vs the local parent base6."""
import os, json, math, itertools, time
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
Z = Path('Z:/'); REPO = Z/'repro_repo'
ROOT = Z/'research'/'lineB'; ROOT.mkdir(parents=True, exist_ok=True)
POOLS = [Z/'research'/'overnight_20260929_new'/'pool', Path('X:/research/overnight_20260929/pool')]
LOG = ROOT/'lineB_history.jsonl'
def say(m):
    print('[%s] %s' % (time.strftime('%H:%M:%S'), m), flush=True)
    LOG.open('a', encoding='utf-8').write(json.dumps({'t': time.strftime('%F %T'), 'msg': m}, ensure_ascii=False)+'\n')
def time_of(tag, seed, fold):
    f = f'{tag}__{seed}__{fold}.npz'
    for p in POOLS:
        q = p/f
        if q.exists():
            with np.load(q) as z: return z['time']
    return None
FOLDS = {}
for fold, src in (('dev0','work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json'),
                  ('dev1','work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json'),
                  ('dev2','work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json')):
    FOLDS[fold] = json.loads((REPO/src).read_text(encoding='utf-8'))['fold']
import csv
with (REPO/'work/v20y_final_20260926/data/train_samples.csv').open(encoding='utf-8-sig', newline='') as fh:
    Y = np.array([[float(r['tap_iron']), float(r['tap_time_len'])] for r in csv.DictReader(fh)])
B6 = [('base',s) for s in (260927,260928,260931,260932,260933,260934)]
DIV = B6 + [('w32',260931),('w32',260932),('d3',260931),('d3',260932),('d4',260932),('p4',260932)]
def stack(members, fold):
    a = [time_of(t,s,fold) for t,s in members]
    return None if any(x is None for x in a) else np.stack(a)
def y_of(fold): return Y[FOLDS[fold]['valid']][:,1]
def dmae(pred, fold, ref):
    y = y_of(fold); d = np.abs(y-pred) - np.abs(y-ref)
    return float(d.mean()), float(d.std(ddof=1)/math.sqrt(len(d)))
def equal(members, fold):
    A = stack(members, fold); return None if A is None else A.mean(0)
def fit_weights(A_list, y_list, n):
    X = np.concatenate([A.T for A in A_list], 0); yy = np.concatenate(y_list, 0)
    def loss(z):
        w = np.exp(z - z.max()); w /= w.sum()
        return float(np.abs(yy - X @ w).mean())
    r = minimize(loss, np.zeros(n), method='Powell', options={'maxiter': 4000, 'xtol': 1e-4, 'ftol': 1e-6})
    w = np.exp(r.x - r.x.max()); return w/w.sum()
def jackknife(members, shrink=0.0):
    out = {}
    for hold in ('dev0','dev1','dev2'):
        tr = [f for f in ('dev0','dev1','dev2') if f != hold]
        A_tr = [stack(members, f) for f in tr]; y_tr = [y_of(f) for f in tr]
        if any(a is None for a in A_tr): return None
        w = fit_weights(A_tr, y_tr, len(members))
        w = (1-shrink)*w + shrink*np.full(len(members), 1/len(members))
        A = stack(members, hold)
        if A is None: return None
        out[hold] = (A.T @ w, w)
    return out
def log_cal(members):
    out = {}
    for hold in ('dev0','dev1','dev2'):
        tr = [f for f in ('dev0','dev1','dev2') if f != hold]
        P = np.concatenate([stack(members, f).mean(0) for f in tr]); Yy = np.concatenate([y_of(f) for f in tr])
        A = np.vstack([np.ones_like(P), np.log(P)]).T
        coef, *_ = np.linalg.lstsq(A, np.log(Yy), rcond=None)
        ph = stack(members, hold).mean(0)
        out[hold] = np.exp(coef[0] + coef[1]*np.log(ph))
    return out
say('LINE B start: aggregation layer on frozen caches')
for name, members in (('parent_base6', B6), ('div12_T5set', DIV)):
    ref = {f: equal(B6, f) for f in ('dev0','dev1','dev2')}
    if any(v is None for v in ref.values()):
        say('missing parent cache for %s' % name); continue
    trials = {}
    q = {f: equal(members, f) for f in ref}
    if all(v is not None for v in q.values()): trials['equal'] = q
    for shrink in (0.0, 0.5):
        jk = jackknife(members, shrink)
        if jk: trials['weights_shrink%.1f' % shrink] = {f: jk[f][0] for f in jk}
    lc = log_cal(members)
    trials['log_cal'] = lc
    for tname, preds in trials.items():
        ds, ts = [], []
        for f in ('dev0','dev1','dev2'):
            d, se = dmae(preds[f], f, ref[f]); ds.append(d); ts.append(d/se if se > 0 else 0)
        neg = sum(1 for d in ds if d < 0); pooled = float(np.mean(ds))
        say('%-14s %-16s d=(%+.5f,%+.5f,%+.5f) t=(%+.2f,%+.2f,%+.2f) -> %s' % (
            name, tname, ds[0], ds[1], ds[2], ts[0], ts[1], ts[2],
            'PROMOTE' if (neg >= 2 and pooled < 0 and abs(float(np.mean(ts))) >= 1.5) else 'pass'))
say('LINE B done')

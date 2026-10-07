import os, json, math, csv
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
Z = Path('Z:/'); REPO = Z/'repro_repo'; ROOT = Z/'research'/'lineUnion'
POOLS = [Z/'research'/'overnight_20260929_new'/'pool', Path('X:/research/overnight_20260929/pool'), Z/'research'/'a4'/'pool', Z/'research'/'a3'/'pool']
def time_of(tag, seed, fold):
    q = '%s__%s__%s.npz' % (tag, seed, fold)
    for p in POOLS:
        if (p/q).exists():
            with np.load(p/q) as z: return z['time']
    return None
FOLDS = {}
for fold, src in (('dev0','work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json'),
                  ('dev1','work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json'),
                  ('dev2','work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json')):
    FOLDS[fold] = json.loads((REPO/src).read_text(encoding='utf-8'))['fold']
with (REPO/'work/v20y_final_20260926/data/train_samples.csv').open(encoding='utf-8-sig', newline='') as fh:
    Y = np.array([[float(r['tap_iron']), float(r['tap_time_len'])] for r in csv.DictReader(fh)])
mem = json.loads((ROOT/'T5_union29_kit'/'model'/'members.json').read_text(encoding='utf-8'))
POOLS = [Z/'research'/'overnight_20260929_new'/'pool', Path('X:/research/overnight_20260929/pool'), Z/'research'/'a4'/'pool', Z/'research'/'a3'/'pool']
MS = [(m['tag'], m['seed']) for m in mem if all(any((p/('%s__%s__%s.npz' % (m['tag'], m['seed'], f))).exists() for p in POOLS) for f in ('dev0','dev1','dev2'))]
print('variant test on members =', len(MS), flush=True)
B6 = [('base', s) for s in (260927,260928,260931,260932,260933,260934)]
FL = ('dev0','dev1','dev2')
def stack(ms, f): return np.stack([time_of(t, s, f) for t, s in ms])
def y_of(f): return Y[FOLDS[f]['valid']][:, 1]
ref = {f: stack(B6, f).mean(0) for f in FL}
def rep(name, pf):
    ds, ts = [], []
    for f in FL:
        d = np.abs(y_of(f)-pf[f]) - np.abs(y_of(f)-ref[f])
        ds.append(float(d.mean())); ts.append(float(d.mean()/(d.std(ddof=1)/math.sqrt(len(d)))))
    neg = sum(1 for d in ds if d < 0); pooled = float(np.mean(ds))
    print('%-14s d=(%+.5f,%+.5f,%+.5f) t=(%+.2f,%+.2f,%+.2f) pooled=%+.5f %s' % (
        name, ds[0], ds[1], ds[2], ts[0], ts[1], ts[2], pooled,
        'PROMOTE' if (neg >= 2 and pooled < 0 and abs(np.mean(ts)) >= 1.5) else 'pass'), flush=True)
rep('equal', {f: stack(MS, f).mean(0) for f in FL})
rep('median', {f: np.median(stack(MS, f), 0) for f in FL})
def trim(f, frac=0.1):
    A = stack(MS, f); k = int(round(frac*A.shape[0])); S = np.sort(A, 0)
    return S[k:A.shape[0]-k].mean(0) if k else A.mean(0)
rep('trim10', {f: trim(f) for f in FL})
rep('trim25', {f: trim(f, 0.25) for f in FL})
avg = {f: (stack(MS, f).mean(0) + np.median(stack(MS, f), 0))/2 for f in FL}
rep('half_equal_med', avg)
for hold in FL:
    tr = [f for f in FL if f != hold]
    P = np.concatenate([stack(MS, f).mean(0) for f in tr]); Yy = np.concatenate([y_of(f) for f in tr])
    A = np.vstack([np.ones_like(P), np.log(P)]).T
    coef, *_ = np.linalg.lstsq(A, np.log(Yy), rcond=None)
    avg[hold] = np.exp(coef[0] + coef[1]*np.log(stack(MS, hold).mean(0)))
rep('union_logcal', avg)

import json, math, itertools
from pathlib import Path
import numpy as np
REPO = Path(r'D:\AI+钢铁\repro_repo'); L = Path(r'D:\AI+钢铁\research\line01')
data_dir = REPO/'work/v20y_final_20260926/data'
frames = np.genfromtxt(data_dir/'train_samples.csv', delimiter=',', dtype=None, encoding='utf-8', names=True)
import csv
with (data_dir/'train_samples.csv').open(encoding='utf-8-sig', newline='') as f:
    rows = list(csv.DictReader(f))
Y = np.array([[float(r['tap_iron']), float(r['tap_time_len'])] for r in rows])
FOLDS = {}
for f in ('dev0','dev1'):
    p = json.loads((REPO/f'work/agent_dream_20260927_v4/evidence/r19b/{f}/PROTOCOL.json').read_text(encoding='utf-8'))
    FOLDS[f] = (np.asarray(p['fold']['train'],int), np.asarray(p['fold']['valid'],int))
P = lambda tag, seed, fold: np.load(L/f'{tag}_{seed}_{fold}.npz')['time']
SEALED = {}
for fold in ('dev0','dev1'):
    for s in (260927,260928):
        with np.load(REPO/f'work/agent_dream_20260927_v4/evidence/r19b/{fold}/jobs/champion_expert_{s}/prediction.npz') as z:
            SEALED[(s,fold)] = z['raw'][:,1]
def base(fold,s):
    return SEALED[(s,fold)] if s in (260927,260928) else P('base',s,fold)
NEW = [260931,260932,260933,260934]
ALL6 = [260927,260928] + NEW
print('=== Stage 0: seed-count curve (Time MAE on the fold), paired t vs 2-seed ===')
for fold in ('dev0','dev1'):
    tr, va = FOLDS[fold]; y = Y[va][:,1]
    preds = {s: base(fold,s) for s in ALL6}
    e2 = np.abs(y - np.mean([preds[s] for s in ALL6[:2]],0))
    out=[]
    for k in range(2,7):
        m = np.mean([preds[s] for s in ALL6[:k]],0); e = np.abs(y-m)
        d = e.mean()-e2.mean(); se = (e-e2).std(ddof=1)/math.sqrt(len(e))
        out.append('%dseed d=%+.5f t=%+.2f' % (k, d, d/se if se>0 else 0))
    print('  %s  %s' % (fold, ' | '.join(out)))
print()
print('=== Stage 0: leave-one-seed-out (6-seed mean minus 5-seed mean), s of MAE ===')
for fold in ('dev0','dev1'):
    tr, va = FOLDS[fold]; y = Y[va][:,1]
    preds = {s: base(fold,s) for s in ALL6}
    full = np.mean([preds[s] for s in ALL6],0); ef = np.abs(y-full)
    for s in ALL6:
        m = np.mean([preds[t] for t in ALL6 if t != s],0); e = np.abs(y-m)
        d = e.mean()-ef.mean(); se=(e-ef).std(ddof=1)/math.sqrt(len(e))
        print('  %s drop %d  dMAE=%+.5f (t=%+.2f) -> that seed %s' % (fold, s, d, d/se if se>0 else 0, 'helps' if d>0 else 'hurts'))
print()
print('=== Stage 0: pairwise signed-residual correlation between seeds ===')
for fold in ('dev0','dev1'):
    tr, va = FOLDS[fold]; y = Y[va][:,1]
    R = np.stack([y - base(fold,s) for s in ALL6])
    C = np.corrcoef(R)
    off = C[np.triu_indices(6,1)]
    print('  %s  mean pairwise corr of residuals = %.4f  (min %.4f max %.4f)' % (fold, off.mean(), off.min(), off.max()))
    print('        ensemble std of the expert mean vs single expert: sigma_mean=%.4f s  sigma_single=%.4f s' % (R.mean(0).std(), R.std(0).mean()))
print()
print('=== diversity composites (paired vs 2-seed and vs 6-seed) ===')
combos = {
 'A base6+w24x2': [( 'base',s) for s in ALL6] + [('w24',260931),('w24',260932)],
 'B base6+d3x2':  [( 'base',s) for s in ALL6] + [('d3',260931),('d3',260932)],
 'C base6+p2x2':  [( 'base',s) for s in ALL6] + [('p2',260931),('p2',260932)],
 'D base6+w24x2+d3x2': [('base',s) for s in ALL6] + [('w24',260931),('w24',260932),('d3',260931),('d3',260932)],
 'E base6+w24+d3+p2 (12)': [('base',s) for s in ALL6] + [('w24',260931),('w24',260932),('d3',260931),('d3',260932),('p2',260931),('p2',260932)],
 'F base6+prod2+w24x2': [('base',s) for s in ALL6] + [('prod',260931),('prod',260932),('w24',260931),('w24',260932)],
}
tot=[]
for name, members in combos.items():
    line=[]
    for fold in ('dev0','dev1'):
        tr, va = FOLDS[fold]; y = Y[va][:,1]
        p = lambda tag,s: base(fold,s) if tag=='base' else P(tag,s,fold)
        m = np.mean([p(t,s) for t,s in members],0); e = np.abs(y-m)
        e2 = np.abs(y-np.mean([base(fold,s) for s in ALL6[:2]],0))
        e6 = np.abs(y-np.mean([base(fold,s) for s in ALL6],0))
        d2=e.mean()-e2.mean(); d6=e.mean()-e6.mean()
        s2=(e-e2).std(ddof=1)/math.sqrt(len(e)); s6=(e-e6).std(ddof=1)/math.sqrt(len(e))
        line.append('%-5s vs2 %+.5f(t%+.2f) vs6 %+.5f(t%+.2f)' % (fold, d2, d2/s2 if s2>0 else 0, d6, d6/s6 if s6>0 else 0))
    print('  %-24s %s' % (name, ' | '.join(line)))

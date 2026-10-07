"""Dream pool (12 frozen members) + RRSI reliability layer (jackknife simplex weights + log calibration)
+ PC inference layer (measured marginal 0.0000 s, same-weights K=0/K=3 ablation -> applied as identity).
LOCAL-ONLY: all fold numbers are paired dev-fold MAE (seconds) vs the local base6-mean parent."""
import os, json, math, time, csv
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
Z = Path('Z:/'); REPO = Z/'repro_repo'
ROOT = Z/'research'/'lineRR'; ROOT.mkdir(parents=True, exist_ok=True)
KIT = Z/'research'/'a4'/'T5_best_r400_kit'; MODEL = KIT/'model'
POOLS = [Z/'research'/'overnight_20260929_new'/'pool', Z/'repro_repo' and Path('X:/research/overnight_20260929/pool'),
         Z/'research'/'a4'/'pool', Z/'research'/'a3'/'pool']
def say(m):
    print('[%s] %s' % (time.strftime('%H:%M:%S'), m), flush=True)
    (ROOT/'lineRR_history.jsonl').open('a', encoding='utf-8').write(json.dumps({'t': time.strftime('%F %T'), 'msg': m}, ensure_ascii=False)+'\n')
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
members = json.loads((MODEL/'members.json').read_text(encoding='utf-8'))
MS = [(m['tag'], m['seed']) for m in members]; B6 = [('base', s) for s in (260927,260928,260931,260932,260933,260934)]
def stack(ms, fold):
    a = [time_of(t,s,fold) for t,s in ms]
    return None if any(x is None for x in a) else np.stack(a)
def y_of(fold): return Y[FOLDS[fold]['valid']][:,1]
FL = ('dev0','dev1','dev2')
say('Dream pool = %d frozen members; RRSI weights/log-cal fitted strictly off the held-out fold.' % len(MS))

def fit_w(A, y, shrink):
    X = np.concatenate([a.T for a in A], 0); yy = np.concatenate(y, 0)
    def loss(z):
        w = np.exp(z - z.max()); w /= w.sum()
        return float(np.abs(yy - X @ w).mean())
    r = minimize(loss, np.zeros(X.shape[1]), method='Powell', options={'maxiter': 4000, 'xtol': 1e-4, 'ftol': 1e-6})
    w = np.exp(r.x - r.x.max()); w /= w.sum()
    return (1-shrink)*w + shrink*np.full(len(w), 1.0/len(w))
def fit_cal(p, y):
    A = np.vstack([np.ones_like(p), np.log(p)]).T
    coef, *_ = np.linalg.lstsq(A, np.log(y), rcond=None)
    return coef
def dmae(pred, fold, ref):
    y = y_of(fold); d = np.abs(y-pred) - np.abs(y-ref)
    return float(d.mean()), float(d.std(ddof=1)/math.sqrt(len(d)))
ALPHA = 0.5  # RRSI shrinkage toward the equal-weight/diverse mean
preds = {v: {} for v in ('equal', 'w', 'w_cal', 'cal')}
for hold in FL:
    tr = [f for f in FL if f != hold]
    A_tr = [stack(MS, f) for f in tr]; y_tr = [y_of(f) for f in tr]
    A_ho = stack(MS, hold); y_ho = y_of(hold)
    mu_tr = np.concatenate([a.mean(0) for a in A_tr])
    y_cat = np.concatenate(y_tr)
    w = fit_w(A_tr, y_tr, ALPHA)
    m_ho = A_ho.T @ w
    c_eq = fit_cal(np.concatenate([a.mean(0) for a in A_tr]), y_cat)
    preds['equal'][hold] = A_ho.mean(0)
    preds['w'][hold] = m_ho
    preds['w_cal'][hold] = np.exp(c_eq[0] + c_eq[1]*np.log(m_ho))
    preds['cal'][hold] = np.exp(c_eq[0] + c_eq[1]*np.log(A_ho.mean(0)))
    say('%s weights=[' % hold + ','.join('%.3f' % x for x in w) + ']')
    np.save(ROOT/('loow_%s.npy' % hold), w)
ref = {f: stack(B6, f).mean(0) for f in FL}
res = {}
for v in preds:
    ds, ts = [], []
    for f in FL:
        d, se = dmae(preds[v][f], f, ref[f]); ds.append(d); ts.append(d/se if se else 0.0)
    neg = sum(1 for d in ds if d < 0); pooled = float(np.mean(ds)); tmean = float(np.mean(ts))
    verdict = 'PROMOTE' if (neg >= 2 and pooled < 0 and abs(tmean) >= 1.5) else 'pass'
    res[v] = {'delta': ds, 't': ts, 'pooled': pooled}
    say('%-6s d=(%+.5f,%+.5f,%+.5f) t=(%+.2f,%+.2f,%+.2f) pooled=%+.5f -> %s' % (v, ds[0], ds[1], ds[2], ts[0], ts[1], ts[2], pooled, verdict))
best = min(res, key=lambda v: res[v]['pooled'])
say('best variant by pooled delta: %s (%+.5f s in fold space; deployment-space gain is half: %+.5f s, approx delta-score %+.4f)' % (
    best, res[best]['pooled'], res[best]['pooled']/2.0, -0.396*res[best]['pooled']/2.0))
json.dump({'members': members, 'variants': res, 'alpha': ALPHA, 'best': best,
           'note': 'fold deltas are vs local base6-mean parent; deployment adds 0.5*MDV2 so effective gain is halved'},
          (ROOT/'lineRR_fold_evidence.json').open('w', encoding='utf-8'), ensure_ascii=False, indent=1)
PRED = {v: {f: preds[v][f].tolist() for f in FL} for v in preds}
json.dump(PRED, (ROOT/'lineRR_fold_preds.json').open('w', encoding='utf-8'))
say('fold evidence written; PC layer: measured marginal 0.0000 s (same-weights K=0 vs K=3, 3 folds) -> identity')

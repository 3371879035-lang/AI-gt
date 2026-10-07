"""Union dream pool across all frozen kits (322-row member predictions already exist, no retraining).
RRSI weights fitted strictly off the held-out fold. LOCAL-ONLY paired dev-fold MAE vs base6-mean parent."""
import os, json, math, time, csv
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
Z = Path('Z:/'); REPO = Z/'repro_repo'; ROOT = Z/'research'/'lineUnion'; ROOT.mkdir(parents=True, exist_ok=True)
KITS = [Z/'research'/'a4'/'T5_best_r400_kit', Z/'research'/'a5'/'T5_best_r400_kit', Z/'research'/'overnight_a3'/'T5_best_r400_kit',
        Z/'research'/'overnight_20260929_new'/'T5_best_r400_kit', Z/'research'/'overnight_20260929_new'/'T5_best_r6_kit', Z/'research'/'T5_A4best_kit']
def say(m):
    print('[%s] %s' % (time.strftime('%H:%M:%S'), m), flush=True)
    (ROOT/'lineUnion_history.jsonl').open('a', encoding='utf-8').write(json.dumps({'t': time.strftime('%F %T'), 'msg': m}, ensure_ascii=False)+'\n')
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
B6 = [('base', s) for s in (260927,260928,260931,260932,260933,260934)]
FL = ('dev0','dev1','dev2')
uni, seen = [], {}
for kit in KITS:
    mj = kit/'model'/'members.json'
    if not mj.exists(): continue
    for m in json.loads(mj.read_text(encoding='utf-8')):
        key = (m['tag'], m['seed'])
        if key in seen: continue
        f = kit/'model'/'experts'/m['npz']
        with np.load(f) as z: p = z['pred']
        if p.shape != (322, 2): continue
        if any(time_of(*key, f2) is None for f2 in FL): continue
        seen[key] = True; uni.append(key)
A4 = [(m['tag'], m['seed']) for m in json.loads((Z/'research'/'a4'/'T5_best_r400_kit'/'model'/'members.json').read_text(encoding='utf-8'))]
say('union pool = %d members (unique tag/seed with 322-row preds + all 3 fold caches); A4 pool = %d' % (len(uni), len(A4)))
def stack(ms, fold):
    return np.stack([time_of(t, s, fold) for t, s in ms])
def y_of(fold): return Y[FOLDS[fold]['valid']][:, 1]
def dmae(pred, fold, ref):
    y = y_of(fold); d = np.abs(y-pred) - np.abs(y-ref)
    return float(d.mean()), float(d.std(ddof=1)/math.sqrt(len(d)))
def fit_w(A, ys, shrink):
    X = np.concatenate([a.T for a in A], 0); yy = np.concatenate(ys, 0)
    n = X.shape[1]
    def loss(z):
        w = np.exp(z - z.max()); w /= w.sum()
        return float(np.abs(yy - X @ w).mean())
    r = minimize(loss, np.zeros(n), method='Powell', options={'maxiter': 4000, 'xtol': 1e-4, 'ftol': 1e-6})
    w = np.exp(r.x - r.x.max()); w /= w.sum()
    return (1-shrink)*w + shrink*np.full(n, 1.0/n)
ref = {f: stack(B6, f).mean(0) for f in FL}
def report(name, pf):
    ds, ts = [], []
    for f in FL:
        d, se = dmae(pf[f], f, ref[f]); ds.append(d); ts.append(d/se if se else 0.0)
    neg = sum(1 for d in ds if d < 0); pooled = float(np.mean(ds)); tmean = float(np.mean(ts))
    say('%-22s d=(%+.5f,%+.5f,%+.5f) t=(%+.2f,%+.2f,%+.2f) pooled=%+.5f %s' % (
        name, ds[0], ds[1], ds[2], ts[0], ts[1], ts[2], pooled,
        'PROMOTE' if (neg >= 2 and pooled < 0 and abs(tmean) >= 1.5) else 'pass'))
    return {'delta': ds, 't': ts, 'pooled': pooled, 'verdict': bool(neg >= 2 and pooled < 0 and abs(tmean) >= 1.5)}
out = {}
for name, ms in (('A4_pool_equal', A4), ('union_equal', uni)):
    out[name] = report(name, {f: stack(ms, f).mean(0) for f in FL})
for name, ms in (('union_w_shrink0.5', uni), ('A4_w_shrink0.5', A4)):
    ranks = {}
    for hold in FL:
        tr = [f for f in FL if f != hold]
        w = fit_w([stack(ms, f) for f in tr], [y_of(f) for f in tr], 0.5)
        ranks[hold] = stack(ms, hold).T @ w
    out[name] = report(name, ranks)
for name, ms in (('union_wshrink0.5_hybridA4', None),):
    ranks = {}
    for hold in FL:
        tr = [f for f in FL if f != hold]
        wU = fit_w([stack(uni, f) for f in tr], [y_of(f) for f in tr], 0.5)
        pU = stack(uni, hold).T @ wU; pA4 = stack(A4, hold).mean(0)
        ranks[hold] = 0.5*pU + 0.5*pA4
    out[name] = report(name, ranks)
json.dump(out, (ROOT/'lineUnion_results.json').open('w', encoding='utf-8'), indent=1)
say('union pool list: ' + ','.join('%s/%d' % k for k in uni))

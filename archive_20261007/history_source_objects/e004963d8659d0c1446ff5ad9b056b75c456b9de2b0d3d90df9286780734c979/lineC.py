"""Line C/D: output-calibration and never-tried aggregation/regime mechanisms.
LOCAL-ONLY: paired dev-fold MAE (s) vs the CURRENT local best (12-member diverse equal pool)."""
import os, json, math, time
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.tree import DecisionTreeRegressor
Z = Path('Z:/'); REPO = Z/'repro_repo'
ROOT = Z/'research'/'lineC'; ROOT.mkdir(parents=True, exist_ok=True)
POOLS = [Z/'research'/'overnight_20260929_new'/'pool', Path('X:/research/overnight_20260929/pool')]
def say(m):
    print('[%s] %s' % (time.strftime('%H:%M:%S'), m), flush=True)
    (ROOT/'lineC_history.jsonl').open('a', encoding='utf-8').write(json.dumps({'t': time.strftime('%F %T'), 'msg': m}, ensure_ascii=False)+'\n')
BANNER = 'LOCAL-ONLY: deltas are paired dev-fold MAE (s) vs the local 12-member equal pool on dev0/dev1/dev2; official receipts never enter.'
def time_of(tag, seed, fold):
    f = '%s__%s__%s.npz' % (tag, seed, fold)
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
    frames = list(csv.DictReader(fh))
Y = np.array([[float(r['tap_iron']), float(r['tap_time_len'])] for r in frames])
SPOUT = np.array([float(r.get('spout_no') or 0) for r in frames])
B6 = [('base',s) for s in (260927,260928,260931,260932,260933,260934)]
DIV = B6 + [('w32',260931),('w32',260932),('d3',260931),('d3',260932),('d4',260932),('p4',260932)]
def mat(members, fold):
    a = [time_of(t,s,fold) for t,s in members]
    return None if any(x is None for x in a) else np.stack(a)
def pred(members, fold): 
    A = mat(members, fold); return None if A is None else A.mean(0)
def yv(fold): return Y[FOLDS[fold]['valid']][:,1]
def sv(fold): return SPOUT[FOLDS[fold]['valid']]
def crit(preds, fold, ref):
    y = yv(fold); d = np.abs(y-preds) - np.abs(y-ref)
    return float(d.mean()), float(d.std(ddof=1)/math.sqrt(len(d)))
say(BANNER)
F3 = ('dev0','dev1','dev2')
base_pred = {f: pred(DIV, f) for f in F3}
if any(v is None for v in base_pred.values()):
    say('missing cache; abort'); raise SystemExit(0)
mechs = {}
mechs['trimmed_mean_1'] = {}
mechs['median'] = {}
for hold in F3:
    A = mat(DIV, hold)
    srt = np.sort(A, axis=0)
    mechs['trimmed_mean_1'][hold] = srt[1:-1].mean(0)
    mechs['median'][hold] = np.median(A, axis=0)
for name in ('iso', 'tree2'):
    mechs[name] = {}
    for hold in F3:
        tr = [f for f in F3 if f != hold]
        P = np.concatenate([base_pred[f] for f in tr]); Yy = np.concatenate([yv(f) for f in tr])
        ph = base_pred[hold]
        if name == 'iso':
            m = IsotonicRegression(out_of_bounds='clip').fit(P, Yy); mechs[name][hold] = m.predict(ph)
        else:
            m = DecisionTreeRegressor(max_depth=2, min_samples_leaf=60).fit(P.reshape(-1,1), Yy)
            mechs[name][hold] = m.predict(ph.reshape(-1,1))
mechs['spout_intercept'] = {}
for hold in F3:
    tr = [f for f in F3 if f != hold]
    res = np.concatenate([yv(f) - base_pred[f] for f in tr]); sptr = np.concatenate([sv(f) for f in tr])
    adj = {}
    for s in np.unique(sptr):
        sel = sptr == s
        adj[s] = float(np.median(res[sel])) if sel.sum() >= 20 else 0.0
    ph = base_pred[hold]; sh = sv(hold)
    mechs['spout_intercept'][hold] = ph + np.array([adj.get(s, 0.0) for s in sh])
say('%-18s %-28s %s' % ('mechanism', 'dev0/dev1/dev2  (dMAE s, t)', 'verdict'))
for name, pr in mechs.items():
    ds, ts = [], []
    for f in F3:
        d, se = crit(pr[f], f, base_pred[f]); ds.append(d); ts.append(d/se if se > 0 else 0)
    neg = sum(1 for d in ds if d < 0); pooled = float(np.mean(ds)); tp = float(np.mean(ts))
    ok = (neg >= 2 and pooled < 0 and abs(tp) >= 1.5)
    say('%-18s (%+.5f,%+.5f,%+.5f) t=(%+.2f,%+.2f,%+.2f) -> %s' % (name, ds[0], ds[1], ds[2], ts[0], ts[1], ts[2], 'PROMOTE' if ok else 'pass'))
say('LINE C/D done')

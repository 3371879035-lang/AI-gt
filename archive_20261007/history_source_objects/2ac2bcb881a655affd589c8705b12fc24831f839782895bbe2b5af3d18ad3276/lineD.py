"""Line D: diversity by row/feature subsampling (attacks the measured 0.98 residual correlation).
LOCAL-ONLY: paired dev-fold MAE (s) vs the local parent base6. No new hyper-parameter search."""
import os, json, math, time, csv
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
import importlib.util, sys
Z = Path('Z:/'); REPO = Z/'repro_repo'
ROOT = Z/'research'/'lineD'; ROOT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO/'work/v20y_final_20260926')); import core
tr = core.read_train(REPO/'work/v20y_final_20260926/data'); te = core.read_test(REPO/'work/v20y_final_20260926/data')
NAMES = list(core.ALL_FEATURES)
X = tr[NAMES].to_numpy(float); Y = tr[['tap_iron','tap_time_len']].to_numpy(float); XE = te[NAMES].to_numpy(float)
BASE = json.loads((REPO/'work/structural_dream_20260927_r03_submission/CANDIDATES.json').read_text(encoding='utf-8'))[0]['recipe']
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
D = load('dist', REPO/'work/structural_dream_20260927_r03_confirm/distribution.py')
FOLDS = {}
for fold, src in (('dev0','work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json'),
                  ('dev1','work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json'),
                  ('dev2','work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json')):
    FOLDS[fold] = json.loads((REPO/src).read_text(encoding='utf-8'))['fold']
def say(m):
    print('[%s] %s' % (time.strftime('%H:%M:%S'), m), flush=True)
    (ROOT/'lineD_history.jsonl').open('a', encoding='utf-8').write(json.dumps({'t': time.strftime('%F %T'), 'msg': m}, ensure_ascii=False)+'\n')
say('BANNER: LOCAL-ONLY paired dev-fold MAE (s) vs local parent base6; official receipts never enter.')
K = 8
def job(args):
    fold, k = args
    f = ROOT/f'{fold}_bag{k}.npz'
    if f.exists():
        with np.load(f) as z: return args, z['time']
    rng = np.random.default_rng(7000 + k)
    tr_idx = np.asarray(FOLDS[fold]['train'])
    rows = rng.choice(tr_idx, size=int(0.85*len(tr_idx)), replace=False)
    core6 = sorted({n for pr in BASE['pair_names'] for n in pr})
    rest = [n for n in NAMES if n not in core6]
    pick = set(core6) | set(rng.choice(rest, size=2, replace=False))
    names = [n for n in NAMES if n in pick]
    feats = [NAMES.index(n) for n in names]
    rec = json.loads(json.dumps(BASE))
    rec['input_features'] = names
    rec['pair_names'] = [pr for pr in rec['pair_names'] if pr[0] in names and pr[1] in names]
    va = np.asarray(FOLDS[fold]['valid'])
    with threadpool_limits(limits=1):
        pred, meta = D.fit_predict(rec, X[rows][:, feats], Y[rows], X[va][:, feats], seed=260931 + k, feature_names=names)
    np.savez_compressed(f, time=pred[:,1], epochs=np.array(meta['selected_epochs']))
    return args, pred[:,1]
jobs = [(fold, k) for fold in ('dev0','dev1','dev2') for k in range(K)]
t0=time.time()
with ThreadPoolExecutor(max_workers=8) as ex: got = dict(ex.map(job, jobs))
say('bagged fits done: %d in %.0fs' % (len(got), time.time()-t0))
POOLS = [Z/'research'/'overnight_20260929_new'/'pool', Z/'research'/'overnight_a2'/'pool']
def base_time(tag, seed, fold):
    q = POOLS[0]/f'{tag}__{seed}__{fold}.npz'
    if q.exists():
        with np.load(q) as z: return z['time']
    return None
B6 = [('base',s) for s in (260927,260928,260931,260932,260933,260934)]
def verdict(pred, fold):
    A=[base_time(t,s,fold) for t,s in B6]
    if any(a is None for a in A): return None
    y = Y[FOLDS[fold]['valid']][:,1]; ref = np.mean(A,0)
    d = np.abs(y-pred) - np.abs(y-ref)
    return float(d.mean()), float(d.std(ddof=1)/math.sqrt(len(d)))
ds=[]; ts=[]
for fold in ('dev0','dev1','dev2'):
    bag = np.mean([got[(fold,k)] for k in range(K)], axis=0)
    dd, se = verdict(bag, fold); ds.append(dd); ts.append(dd/se if se>0 else 0)
    say('bag8 %s d=%+.5f t=%+.2f' % (fold, dd, ts[-1]))
neg = sum(1 for d in ds if d<0); pooled=float(np.mean(ds)); tp=float(np.mean(ts))
say('BAG8 SUMMARY d=(%+.5f,%+.5f,%+.5f) t=(%+.2f,%+.2f,%+.2f) neg=%d/3 -> %s' % (
    ds[0],ds[1],ds[2],ts[0],ts[1],ts[2],neg,'PROMOTE' if (neg>=2 and pooled<0 and abs(tp)>=1.5) else 'pass'))
# residual correlation between bagged experts vs seed-only experts (the mechanism check)
for fold in ('dev0','dev1'):
    A = np.stack([got[(fold,k)] for k in range(K)])
    y = Y[FOLDS[fold]['valid']][:,1]; R = y[None,:] - A
    C = np.corrcoef(R); off = C[np.triu_indices(K,1)]
    say('corr(bag experts) %s mean=%.4f  (seed-only baseline was ~0.98)' % (fold, off.mean()))
say('LINE D done')

import os, json, itertools, math, time
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
import importlib.util, sys
REPO = Path(r'D:\AI+钢铁\repro_repo')
OUT = Path(r'D:\AI+钢铁\research\line01'); OUT.mkdir(parents=True, exist_ok=True)
def load(name, p):
    s = importlib.util.spec_from_file_location(name, p); m = importlib.util.module_from_spec(s)
    sys.modules[name] = m; s.loader.exec_module(m); return m
D = load('dist', REPO/'work/structural_dream_20260927_r03_confirm/distribution.py')
sys.path.insert(0, str(REPO/'work/v20y_final_20260926'))
import core
data = core.read_train(REPO/'work/v20y_final_20260926/data')
names = list(core.ALL_FEATURES)
X = data[names].to_numpy(float); Y = data[['tap_iron','tap_time_len']].to_numpy(float)
FOLDS = {}
for f in ('dev0','dev1'):
    p = json.loads((REPO/f'work/agent_dream_20260927_v4/evidence/r19b/{f}/PROTOCOL.json').read_text(encoding='utf-8'))
    FOLDS[f] = (np.asarray(p['fold']['train'], int), np.asarray(p['fold']['valid'], int))
BASE = json.loads((REPO/'work/structural_dream_20260927_r03_submission/CANDIDATES.json').read_text(encoding='utf-8'))[0]['recipe']
PAIRS = BASE['pair_names']
def variant(tag):
    r = json.loads(json.dumps(BASE))
    if tag == 'base': return r
    if tag == 'w12': r['width'] = 12; return r
    if tag == 'w24': r['width'] = 24; return r
    if tag == 'd3': r['depth'] = 3; return r
    if tag == 'prod': r['interaction_kind'] = 'product'; return r
    if tag == 'quant': r['mode'] = 'auxiliary_quantiles'; r['aux_weight'] = 0.2; return r
    if tag == 'p2': r['pair_names'] = PAIRS[:2]; return r
    if tag == 'p5': r['pair_names'] = PAIRS + [['hot_air_temp','coke_rate'], ['furnace_throat_temp','all_quality']]; return r
    raise KeyError(tag)
NEW_SEEDS = [260931, 260932, 260933, 260934]
GRID = [('base', s) for s in NEW_SEEDS] + [(t, s) for t in ('w12','w24','d3','prod','quant','p2','p5') for s in (260931, 260932)]
def fit(job):
    tag, seed, fold = job
    f = OUT/f'{tag}_{seed}_{fold}.npz'
    if f.exists():
        with np.load(f) as z: return job, z['time'], z['iron']
    tr, va = FOLDS[fold]
    rec = variant(tag)
    with threadpool_limits(limits=1):
        pred, meta = D.fit_predict(rec, X[tr], Y[tr], X[va], seed=seed, feature_names=names)
    np.savez_compressed(f, time=pred[:,1], iron=pred[:,0], epochs=np.array(meta['selected_epochs']))
    return job, pred[:,1], pred[:,0]
jobs = [(t, s, f) for (t, s) in GRID for f in ('dev0','dev1')]
print('fits to run:', len(jobs), flush=True)
t0 = time.time()
res = {}
with ThreadPoolExecutor(max_workers=10) as ex:
    for job, tm, ir in ex.map(fit, jobs): res[(job[0], job[1], job[2])] = tm
print('fits done %.0fs' % (time.time()-t0), flush=True)
# existing champion experts from the sealed evidence (original, not retrained)
for fold in ('dev0','dev1'):
    for s in (260927, 260928):
        p = REPO/f'work/agent_dream_20260927_v4/evidence/r19b/{fold}/jobs/champion_expert_{s}/prediction.npz'
        with np.load(p) as z: res[('base', s, fold)] = z['raw'][:,1]
def wmape_time(y, p): return float(np.abs(y-p).sum()/np.abs(y).sum())
rows = []
for fold in ('dev0','dev1'):
    tr, va = FOLDS[fold]; y = Y[va][:,1]
    def err(pred): return np.abs(y-pred)
    cands = {
      '2seed (T2 config)': np.mean([res[('base',s,fold)] for s in (260927,260928)], axis=0),
      '3seed': np.mean([res[('base',s,fold)] for s in (260927,260928,260931)], axis=0),
      '6seed (T2)': np.mean([res[('base',s,fold)] for s in (260927,260928,260931,260932,260933,260934)], axis=0),
      '6seed median': np.median([res[('base',s,fold)] for s in (260927,260928,260931,260932,260933,260934)], axis=0),
      '6seed trim-mean': (lambda A: (A.sum(0)-A.min(0)-A.max(0))/(len(A)-2))(
            np.stack([res[('base',s,fold)] for s in (260927,260928,260931,260932,260933,260934)])),
      'div8 (base6+prod2..)': np.mean([res[('base',s,fold)] for s in (260927,260928,260931,260932,260933,260934)]
                                      + [res[('prod',s,fold)] for s in (260931,260932)]
                                      + [res[('w24',s,fold)] for s in (260931,260932)], axis=0),
    }
    base = cands['2seed (T2 config)']
    for k, v in cands.items():
        e = err(v); eb = err(base)
        d = e.mean()-eb.mean()
        se = (e-eb).std(ddof=1)/math.sqrt(len(e))
        rows.append((fold, k, wmape_time(y,v), d, se, d/se if se>0 else 0.0))
print()
print('%-6s %-22s %10s %11s %10s %7s' % ('fold','aggregation','wmape_t','dMAE(s)','se','t'))
for fold,k,w,d,se,t in rows:
    print('%-6s %-22s %10.6f %11.5f %10.5f %7.2f' % (fold,k,w,d,se,t))
json.dump([dict(fold=f,agg=k,wmape=w,dmae=d,se=se,t=t) for f,k,w,d,se,t in rows], open(OUT/'AGG_TABLE.json','w'), indent=1)
print()
print('--- single-config time wmape on each fold (screening) ---')
for tag in ('base','w12','w24','d3','prod','quant','p2','p5'):
    line = []
    for fold in ('dev0','dev1'):
        tr, va = FOLDS[fold]; y = Y[va][:,1]
        ps = [res[(tag,s,fold)] for s in (260931,260932) if (tag,s,fold) in res]
        line.append(np.mean([wmape_time(y,p) for p in ps]))
    print('   %-6s dev0=%.6f dev1=%.6f' % (tag, line[0], line[1]))

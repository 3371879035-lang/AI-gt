import os, json, time, shutil, zipfile, hashlib
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
import importlib.util, sys
REPO = Path(r'D:\AI+钢铁\repro_repo'); KIT = Path(r'D:\AI+钢铁\T2_repro_kit')
OUT = Path(r'D:\AI+钢铁\research\t4'); OUT.mkdir(parents=True, exist_ok=True)
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
D = load('dist', REPO/'work/structural_dream_20260927_r03_confirm/distribution.py')
sys.path.insert(0, str(REPO/'work/v20y_final_20260926')); import core
tr = core.read_train(REPO/'work/v20y_final_20260926/data'); te = core.read_test(REPO/'work/v20y_final_20260926/data')
names = list(core.ALL_FEATURES)
X = tr[names].to_numpy(float); Y = tr[['tap_iron','tap_time_len']].to_numpy(float)
XE = te[names].to_numpy(float)
BASE = json.loads((REPO/'work/structural_dream_20260927_r03_submission/CANDIDATES.json').read_text(encoding='utf-8'))[0]['recipe']
def variant(tag):
    r = json.loads(json.dumps(BASE))
    if tag=='w24': r['width']=24
    elif tag=='d3': r['depth']=3
    elif tag=='p2': r['pair_names']=BASE['pair_names'][:2]
    else: raise KeyError(tag)
    return r
JOBS = [(t,s) for t in ('w24','d3','p2') for s in (260931,260932)]
def fit(job):
    tag,seed = job; f = OUT/f'{tag}_{seed}.npz'
    if f.exists():
        with np.load(f) as z: return job, z['pred']
    with threadpool_limits(limits=1):
        pred, meta = D.fit_predict(variant(tag), X, Y, XE, seed=seed, feature_names=names)
    np.savez_compressed(f, pred=pred, epochs=np.array(meta['selected_epochs']))
    return job, pred
t0=time.time()
with ThreadPoolExecutor(max_workers=6) as ex: res = dict(ex.map(fit, JOBS))
print('full-train diverse experts fitted: %d in %.0fs' % (len(res), time.time()-t0), flush=True)
def kit_expert(seed):
    with np.load(KIT/'experts'/f'pred_{seed}.npz') as z: return z['pred']
base6 = {s: kit_expert(s) for s in (260927,260928,260931,260932,260933,260934)}
with np.load(KIT/'baseline'/'mdv2_time.npz') as z: base_time = z['base_time']
champ = np.genfromtxt(KIT/'champion'/'ProductAugmented_322_result.csv', delimiter=',', dtype=None, encoding='utf-8', names=True)
ids = [str(x) for x in champ['sample_id']]
iron = np.array([float(x) for x in champ['pred_tap_iron']])
def assemble(members, name):
    times = []
    for tag, seed in members:
        times.append(base6[seed][:,1] if tag=='base' else res[(tag,seed)][:,1])
    t = 0.5*base_time + 0.5*np.mean(times, axis=0)
    csvp = OUT/f'{name}.csv'
    with open(csvp,'w',newline='',encoding='utf-8') as f:
        f.write('sample_id,pred_tap_iron,pred_tap_time_len\n')
        for sid, ir, tt in zip(ids, iron, t): f.write('%s,%.10f,%.10f\n' % (sid, ir, tt))
    zp = Path(r'D:\AI+钢铁')/f'求放过_{name}_322_submission.zip'
    if zp.exists(): zp.unlink()
    with zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED) as z: z.write(csvp, arcname='result.csv')
    d = t - np.array([float(x) for x in np.genfromtxt(KIT/'result.csv', delimiter=',', dtype=None, encoding='utf-8', names=True)['pred_tap_time_len']])
    print('%-26s members=%2d  mean|dt|=%.4f s  max|dt|=%.4f s  zip=%d B  sha=%s' % (
        name, len(members), np.abs(d).mean(), np.abs(d).max(), zp.stat().st_size, hashlib.sha256(zp.read_bytes()).hexdigest()[:16]))
    return zp, csvp, t
B6 = [('base',s) for s in (260927,260928,260931,260932,260933,260934)]
W = [('w24',260931),('w24',260932)]; D3=[('d3',260931),('d3',260932)]; P2=[('p2',260931),('p2',260932)]
assemble(B6+W,        'T4a_8seed_w24')
assemble(B6+D3,       'T4b_8seed_d3')
assemble(B6+W+D3,     'T4c_10seed_w24d3')
assemble(B6+W+D3+P2,  'T4d_12seed_w24d3p2')
json.dump({'fitted': {f'{t}_{s}': float(np.abs(res[(t,s)][:,1]).mean()) for t,s in JOBS}},
          open(OUT/'T4_FIT_SUMMARY.json','w'), indent=1)

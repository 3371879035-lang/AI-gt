"""Freeze A4's current best greedy pool into a submission candidate + byte-exact kit."""
import os, re, json, math, shutil, hashlib, zipfile, subprocess, sys, time
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
import importlib.util
Z = Path('Z:/'); REPO = Z/'repro_repo'; KIT2 = Z/'T2_repro_kit'
A4 = Z/'research'/'a4'
digs = sorted(A4.glob('DIGEST_round*.md'), key=lambda p: int(re.search(r'(\d+)', p.stem).group(1)))
txt = digs[-1].read_text(encoding='utf-8')
adds = re.findall(r"greedy \+\(\'(\w+)\', (\d+)\)", txt)
B6 = [('base', s) for s in (260927, 260928, 260931, 260932, 260933, 260934)]
MEM = B6 + [(t, int(s)) for t, s in adds]
print('digest:', digs[-1].name)
print('members = base6 +', [(t, s) for t, s in adds], ' total', len(MEM))
NAME = 'T5_A4_best'
OUT = Z/'research'/(NAME + '_kit')
if OUT.exists(): shutil.rmtree(OUT)
(OUT/'model'/'experts').mkdir(parents=True); (OUT/'code').mkdir()
FULL = A4/'full'; FULL.mkdir(parents=True, exist_ok=True)
BASE = json.loads((REPO/'work/structural_dream_20260927_r03_submission/CANDIDATES.json').read_text(encoding='utf-8'))[0]['recipe']
P0 = BASE['pair_names']
def cfg(tag):
    r = json.loads(json.dumps(BASE))
    if tag == 'w12': r['width']=12
    elif tag == 'w20': r['width']=20
    elif tag == 'w24': r['width']=24
    elif tag == 'w28': r['width']=28
    elif tag == 'w32': r['width']=32
    elif tag == 'd3': r['depth']=3
    elif tag == 'd4': r['depth']=4
    elif tag == 'd5': r['depth']=5
    elif tag == 'prod': r['interaction_kind']='product'
    elif tag == 'quant': r['mode']='auxiliary_quantiles'; r['aux_weight']=0.2
    elif tag == 'p1': r['pair_names']=P0[:1]
    elif tag == 'p2': r['pair_names']=P0[:2]
    elif tag == 'p4': r['pair_names']=P0+[['hot_air_temp','coke_rate']]
    elif tag == 'p6': r['pair_names']=P0+[['hot_air_temp','coke_rate'],['furnace_throat_temp','all_quality'],['air_press_ratio','spout_no']]
    elif tag == 'base': pass
    else: raise KeyError(tag)
    return r
sys.path.insert(0, str(REPO/'work/v20y_final_20260926')); import core
tr = core.read_train(REPO/'work/v20y_final_20260926/data'); te = core.read_test(REPO/'work/v20y_final_20260926/data')
NAMES=list(core.ALL_FEATURES); X=tr[NAMES].to_numpy(float); Y=tr[['tap_iron','tap_time_len']].to_numpy(float); XE=te[NAMES].to_numpy(float)
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
D = load('dist', REPO/'work/structural_dream_20260927_r03_confirm/distribution.py')
def fit(job):
    tag, seed = job; f = FULL/f'{tag}_{seed}.npz'
    if f.exists():
        with np.load(f) as z: return job, z['pred']
    with threadpool_limits(limits=1):
        pred, meta = D.fit_predict(cfg(tag), X, Y, XE, seed=seed, feature_names=NAMES)
    np.savez_compressed(f, pred=pred, epochs=np.array(meta['selected_epochs'])); return job, pred
jobs = [j for j in MEM if j[0] != 'base']
t0 = time.time()
with ThreadPoolExecutor(max_workers=8) as ex: R = dict(ex.map(fit, jobs))
print('full-train fits: %d in %.0fs' % (len(R), time.time()-t0))
rows = []
for i, (tag, seed) in enumerate(MEM):
    if tag == 'base':
        with np.load(KIT2/'experts'/f'pred_{seed}.npz') as z: arr = z['pred']
    else: arr = R[(tag, seed)]
    dst = OUT/'model'/'experts'/f'{i:02d}_{tag}_{seed}.npz'
    np.savez_compressed(dst, pred=arr)
    rows.append(dict(index=i, tag=tag, seed=seed, npz=dst.name, sha256=hashlib.sha256(dst.read_bytes()).hexdigest()))
(OUT/'model'/'members.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding='utf-8')
shutil.copy2(KIT2/'baseline'/'mdv2_time.npz', OUT/'model'/'mdv2_time.npz')
shutil.copy2(KIT2/'champion'/'ProductAugmented_322_result.csv', OUT/'model'/'champion_iron.csv')
(OUT/'code'/'assemble.py').write_text('''"""Assemble __N__: Time = 0.5*MDV2 + 0.5*mean(listed experts); Iron = parent iron (byte-identical)."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; MODEL = HERE.parent/'model'
def assemble(out=None):
    members = json.loads((MODEL/'members.json').read_text(encoding='utf-8'))
    with np.load(MODEL/'mdv2_time.npz') as z: base = z['base_time'].copy()
    times = []
    for m in members:
        with np.load(MODEL/'experts'/m['npz']) as z:
            a = z['pred']
            if a.shape != (322, 2): raise ValueError(m['npz'])
            times.append(a[:, 1])
    t = 0.5*base + 0.5*np.mean(times, axis=0)
    rows = np.genfromtxt(MODEL/'champion_iron.csv', delimiter=',', dtype=None, encoding='utf-8', names=True)
    iron = np.array([float(x) for x in rows['pred_tap_iron']])
    with (MODEL/'champion_iron.csv').open(encoding='utf-8-sig') as f:
        ids = [l.split(',')[0] for l in f.read().splitlines()[1:]]
    p = Path(out) if out else Path.cwd()/'result.csv'
    with open(p, 'w', newline='', encoding='utf-8') as f:
        f.write('sample_id,pred_tap_iron,pred_tap_time_len\\n')
        for sid, ir, tt in zip(ids, iron, t): f.write('%s,%.10f,%.10f\\n' % (sid, ir, tt))
    return p
if __name__ == '__main__':
    q = assemble(sys.argv[1] if len(sys.argv) > 1 else None)
    print('wrote', q, hashlib.sha256(q.read_bytes()).hexdigest())
'''.replace('__N__', NAME), encoding='utf-8')
CSV = OUT/'result.csv'
subprocess.run([sys.executable, str(OUT/'code'/'assemble.py'), str(CSV)], check=True, capture_output=True)
ZIP = Z/f'qiufangguo_{NAME}_322_submission.zip'
if ZIP.exists(): ZIP.unlink()
with zipfile.ZipFile(ZIP, 'w', zipfile.ZIP_DEFLATED) as z: z.write(CSV, arcname='result.csv')
chk = OUT/'check.csv'
subprocess.run([sys.executable, str(OUT/'code'/'assemble.py'), str(chk)], check=True, capture_output=True)
print('ZIP:', ZIP.name, ZIP.stat().st_size, 'sha256', hashlib.sha256(ZIP.read_bytes()).hexdigest()[:16])
print('KIT byte-exact:', chk.read_bytes() == zipfile.ZipFile(ZIP).read('result.csv'))
print('members:', len(rows))

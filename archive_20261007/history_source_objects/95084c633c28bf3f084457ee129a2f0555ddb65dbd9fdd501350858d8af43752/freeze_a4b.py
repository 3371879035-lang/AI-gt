"""Recompute A4's greedy pool from its own cache, then freeze + verify. LOCAL-ONLY judge."""
import os, json, math, shutil, hashlib, zipfile, subprocess, sys, time
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
import importlib.util
Z=Path('Z:/'); A4=Z/'research'/'a4'; POOL=A4/'pool'
import csv
with (Z/'repro_repo/work/v20y_final_20260926/data/train_samples.csv').open(encoding='utf-8-sig', newline='') as fh:
    rows=list(csv.DictReader(fh))
Y=np.array([[float(r['tap_iron']),float(r['tap_time_len'])] for r in rows])
REPO=Z/'repro_repo'
FOLDS={}
for fold,src in (('dev0','work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json'),
                 ('dev1','work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json'),
                 ('dev2','work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json')):
    FOLDS[fold]=json.loads((REPO/src).read_text(encoding='utf-8'))['fold']
def T(tag,seed,fold):
    f=POOL/f'{tag}__{seed}__{fold}.npz'
    if not f.exists(): return None
    with np.load(f) as z: return z['time']
B6=[('base',s) for s in (260927,260928,260931,260932,260933,260934)]
def pred(mem,fold):
    a=[T(t,s,fold) for t,s in mem]
    return None if any(x is None for x in a) else np.mean(a,axis=0)
ref={f:pred(B6,f) for f in FOLDS}
def score(mem):
    ds=[]
    for f in FOLDS:
        p=pred(mem,f)
        if p is None: return 9e9
        y=Y[FOLDS[f]['valid']][:,1]; ds.append(float((np.abs(y-p)-np.abs(y-ref[f])).mean()))
    return float(np.mean(ds))
cands=[(p.stem.split('__')[0], int(p.stem.split('__')[1])) for p in POOL.glob('*.npz') if p.stem.split('__')[0]!='base']
cur=list(B6); best=score(cur); added=[]
for step in range(8):
    bi=None; bv=best
    for c in cands:
        if c in cur: continue
        v=score(cur+[c])
        if v<bv-0.0005: bv=v; bi=c
    if bi is None: break
    cur.append(bi); added.append(bi); best=bv
print('greedy pool: base6 +', added, ' meanDelta %.5f' % best)
for f in FOLDS:
    y=Y[FOLDS[f]['valid']][:,1]; p=pred(cur,f); d=np.abs(y-p)-np.abs(y-ref[f])
    print('   %s d=%+.5f t=%+.2f' % (f, d.mean(), d.mean()/(d.std(ddof=1)/math.sqrt(len(d)))))
FULL=A4/'full'; FULL.mkdir(parents=True, exist_ok=True)
BASE=json.loads((REPO/'work/structural_dream_20260927_r03_submission/CANDIDATES.json').read_text(encoding='utf-8'))[0]['recipe']; P0=BASE['pair_names']
def cfg(t):
    r=json.loads(json.dumps(BASE))
    if t=='w12': r['width']=12
    elif t=='w20': r['width']=20
    elif t=='w24': r['width']=24
    elif t=='w28': r['width']=28
    elif t=='w32': r['width']=32
    elif t=='d3': r['depth']=3
    elif t=='d4': r['depth']=4
    elif t=='d5': r['depth']=5
    elif t=='prod': r['interaction_kind']='product'
    elif t=='quant': r['mode']='auxiliary_quantiles'; r['aux_weight']=0.2
    elif t=='p1': r['pair_names']=P0[:1]
    elif t=='p2': r['pair_names']=P0[:2]
    elif t=='p3': r['pair_names']=P0[:2]+[['hot_air_temp','coke_rate']]
    elif t=='p4': r['pair_names']=P0+[['hot_air_temp','coke_rate']]
    elif t=='p6': r['pair_names']=P0+[['hot_air_temp','coke_rate'],['furnace_throat_temp','all_quality'],['air_press_ratio','spout_no']]
    elif t=='base': pass
    else: raise KeyError(t)
    return r
sys.path.insert(0,str(REPO/'work/v20y_final_20260926')); import core
tr=core.read_train(REPO/'work/v20y_final_20260926/data'); te=core.read_test(REPO/'work/v20y_final_20260926/data')
NAMES=list(core.ALL_FEATURES); X=tr[NAMES].to_numpy(float); YE=tr[['tap_iron','tap_time_len']].to_numpy(float); XE=te[NAMES].to_numpy(float)
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
D=load('dist', REPO/'work/structural_dream_20260927_r03_confirm/distribution.py')
def fit(j):
    t,s=j; f=FULL/f'{t}_{s}.npz'
    if f.exists():
        with np.load(f) as z: return j, z['pred']
    with threadpool_limits(limits=1):
        p,meta=D.fit_predict(cfg(t),X,YE,XE,seed=s,feature_names=NAMES)
    np.savez_compressed(f,pred=p); return j,p
jobs=[j for j in cur if j[0]!='base']
t0=time.time()
with ThreadPoolExecutor(max_workers=8) as ex: R=dict(ex.map(fit,jobs))
print('full-train fits %d in %.0fs' % (len(R), time.time()-t0))
NAME='T5_A4best'; OUT=Z/'research'/(NAME+'_kit')
if OUT.exists(): shutil.rmtree(OUT)
(OUT/'model'/'experts').mkdir(parents=True); (OUT/'code').mkdir()
KIT2=Z/'T2_repro_kit'; mrows=[]
for i,(t,s) in enumerate(cur):
    if t=='base':
        with np.load(KIT2/'experts'/f'pred_{s}.npz') as z: arr=z['pred']
    else: arr=R[(t,s)]
    d=OUT/'model'/'experts'/f'{i:02d}_{t}_{s}.npz'; np.savez_compressed(d,pred=arr)
    mrows.append(dict(index=i,tag=t,seed=s,npz=d.name,sha256=hashlib.sha256(d.read_bytes()).hexdigest()))
(OUT/'model'/'members.json').write_text(json.dumps(mrows,ensure_ascii=False,indent=1),encoding='utf-8')
shutil.copy2(KIT2/'baseline'/'mdv2_time.npz', OUT/'model'/'mdv2_time.npz')
shutil.copy2(KIT2/'champion'/'ProductAugmented_322_result.csv', OUT/'model'/'champion_iron.csv')
(OUT/'code'/'assemble.py').write_text(open(str(Z/'research'/'T5_A4_best_kit'/'code'/'assemble.py'),encoding='utf-8').read().replace('T5_A4_best','T5_A4best'), encoding='utf-8')
CSV=OUT/'result.csv'
subprocess.run([sys.executable,str(OUT/'code'/'assemble.py'),str(CSV)],check=True,capture_output=True)
ZIP=Z/(NAME+'_322_submission.zip')
if ZIP.exists(): ZIP.unlink()
with zipfile.ZipFile(ZIP,'w',zipfile.ZIP_DEFLATED) as z: z.write(CSV,arcname='result.csv')
chk=OUT/'check.csv'; subprocess.run([sys.executable,str(OUT/'code'/'assemble.py'),str(chk)],check=True,capture_output=True)
print('ZIP:', ZIP.name, ZIP.stat().st_size, 'sha256', hashlib.sha256(ZIP.read_bytes()).hexdigest()[:16], 'members', len(mrows))
print('KIT byte-exact:', chk.read_bytes()==zipfile.ZipFile(ZIP).read('result.csv'))

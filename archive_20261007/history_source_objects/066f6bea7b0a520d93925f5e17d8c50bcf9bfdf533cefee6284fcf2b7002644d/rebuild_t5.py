import os, json, shutil, zipfile, hashlib, subprocess, sys, time
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
import importlib.util
Z = Path('Z:/'); REPO = Z/'repro_repo'; KIT2 = Z/'T2_repro_kit'
OUT = Z/'research'/'overnight_20260929_new'/'T5_best_r6_kit'
FULL = Z/'research'/'overnight_20260929_new'/'_full'; FULL.mkdir(parents=True, exist_ok=True)
ZIP = Z/'T5_best_r6_322_submission.zip'
if not ZIP.exists():
    cand = list((Path('X:/')).glob('*T5_best_r6*322_submission.zip'))
    if cand: shutil.copy2(cand[0], ZIP)
print('reference zip:', ZIP.exists(), ZIP.stat().st_size if ZIP.exists() else 0)
ref = zipfile.ZipFile(ZIP).read('result.csv')
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
D = load('dist', REPO/'work'/'structural_dream_20260927_r03_confirm'/'distribution.py')
sys.path.insert(0, str(REPO/'work'/'v20y_final_20260926')); import core
tr = core.read_train(REPO/'work'/'v20y_final_20260926'/'data'); te = core.read_test(REPO/'work'/'v20y_final_20260926'/'data')
NAMES=list(core.ALL_FEATURES); X=tr[NAMES].to_numpy(float); Y=tr[['tap_iron','tap_time_len']].to_numpy(float); XE=te[NAMES].to_numpy(float)
BASE=json.loads((REPO/'work'/'structural_dream_20260927_r03_submission'/'CANDIDATES.json').read_text(encoding='utf-8'))[0]['recipe']; P0=BASE['pair_names']
def cfg(tag):
    r=json.loads(json.dumps(BASE))
    if tag=='w24': r['width']=24
    elif tag=='d3': r['depth']=3
    elif tag=='p2': r['pair_names']=P0[:2]
    else: raise KeyError(tag)
    return r
MEM = [('base',s) for s in (260927,260928,260931,260932,260933,260934)] + [('w24',260931),('w24',260932),('d3',260931),('d3',260932),('p2',260931),('p2',260932)]
def fit(job):
    tag,seed=job; f=FULL/f'{tag}_{seed}.npz'
    if f.exists():
        with np.load(f) as z: return job, z['pred']
    with threadpool_limits(limits=1):
        pred,meta=D.fit_predict(cfg(tag),X,Y,XE,seed=seed,feature_names=NAMES)
    np.savez_compressed(f,pred=pred,epochs=np.array(meta['selected_epochs'])); return job,pred
jobs=[j for j in MEM if j[0]!='base']
t0=time.time()
with ThreadPoolExecutor(max_workers=6) as ex: R=dict(ex.map(fit,jobs))
print('full-train fits: %d in %.0fs' % (len(R), time.time()-t0), flush=True)
if OUT.exists(): shutil.rmtree(OUT)
(OUT/'model'/'experts').mkdir(parents=True); (OUT/'code').mkdir()
rows=[]
for i,(tag,seed) in enumerate(MEM):
    if tag=='base':
        with np.load(KIT2/'experts'/f'pred_{seed}.npz') as z: arr=z['pred']
    else: arr=R[(tag,seed)]
    dst=OUT/'model'/'experts'/f'{i:02d}_{tag}_{seed}.npz'
    np.savez_compressed(dst,pred=arr)
    rows.append(dict(index=i,tag=tag,seed=seed,npz=dst.name,sha256=hashlib.sha256(dst.read_bytes()).hexdigest()))
(OUT/'model'/'members.json').write_text(json.dumps(rows,ensure_ascii=False,indent=1),encoding='utf-8')
shutil.copy2(KIT2/'baseline'/'mdv2_time.npz', OUT/'model'/'mdv2_time.npz')
shutil.copy2(KIT2/'champion'/'ProductAugmented_322_result.csv', OUT/'model'/'champion_iron.csv')
src=(Path('X:/')/'research'/'T5_best_r6_kit'/'code'/'assemble.py')
if src.exists(): shutil.copy2(src, OUT/'code'/'assemble.py')
else:
    txt = (Z/'driver'/'overnight_z.py').read_text(encoding='utf-8')
    i = txt.find("(kit/'code'/'assemble.py').write_text(")
    print('assemble source fallback needed:', i>0)
tmp = OUT/'check.csv'
subprocess.run([sys.executable, str(OUT/'code'/'assemble.py'), str(tmp)], check=True, capture_output=True)
ok = tmp.read_bytes()==ref
print('T5 kit rebuilt, members=%d, BYTE-IDENTICAL to shipped zip: %s' % (len(rows), ok))

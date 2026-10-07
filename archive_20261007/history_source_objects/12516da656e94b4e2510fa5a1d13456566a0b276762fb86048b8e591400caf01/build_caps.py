from pathlib import Path
import json, hashlib
import numpy as np

ROOT=Path(__file__).parent
DATA=Path(r'D:/AI+钢铁2/research/20261002_until22/data/dataset.npz')
V12=Path(r'D:/AI+钢铁4/research/overnight_cpu_20261005/strict_program_dream_v12/caps')
PARENT=Path(r'D:/AI+钢铁4/research/overnight_cpu_20261005/pair_graph_20_causal_v1/run_20261005_030144/parent_capsules')
OUT=ROOT/'caps'; OUT.mkdir(exist_ok=True)
z=np.load(DATA,allow_pickle=False); X=z['X'].astype(np.float32); y=z['y'].astype(np.float32)
manifest={'schema':'strict_projection_v18_capsule_manifest','outer_labels_absent':True,'query_labels':None,'data_source_sha256':hashlib.sha256(DATA.read_bytes()).hexdigest(),'worlds':[]}
for d in range(3):
    s=np.load(V12/f'dev{d}.npz',allow_pickle=False); p=np.load(PARENT/f'dev{d}.npz',allow_pickle=False)
    a=p['a'].astype(np.int64); vi=p['vi'].astype(np.int64)
    # Fit targets are copied from the strict FIT capsule, while raw features and
    # query inputs come from the official local dataset. Query labels never enter.
    yf=s['fit_targets'].astype(np.float32); yf0=y[a]
    if np.max(np.abs(yf-yf0))>1e-3: raise RuntimeError(f'fit target mismatch dev{d}')
    out=OUT/f'dev{d}.npz'
    np.savez_compressed(out, schema=np.array(['strict_projection_v18']), X_fit=X[a], y_fit=yf, parent_fit_oof=p['pa'].astype(np.float32), X_query=X[vi], parent_query=p['pv'].astype(np.float32),
        fold_train_0=s['fold_train_0'], fold_hold_0=s['fold_hold_0'], fold_train_1=s['fold_train_1'], fold_hold_1=s['fold_hold_1'], fold_train_2=s['fold_train_2'], fold_hold_2=s['fold_hold_2'])
    manifest['worlds'].append({'world_id':f'dev{d}','path':str(out),'n_fit':int(len(a)),'n_query':int(len(vi)),'n_features':22,'query_labels_absent':True,'fit_y_max_abs_diff':float(np.max(np.abs(yf-yf0))),'parent_sha256':hashlib.sha256((PARENT/f'dev{d}.npz').read_bytes()).hexdigest()})
(ROOT/'CAPSULE_MANIFEST.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print(json.dumps(manifest,indent=2))

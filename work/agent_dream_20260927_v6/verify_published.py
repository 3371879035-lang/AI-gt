"""Recompute paired local scores and validate compact evidence without runs/."""
from pathlib import Path
import hashlib
import json
import numpy as np
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def score(y,p):
    if y.shape!=p.shape or not np.isfinite(p).all() or (p<=0).any():raise ValueError('Invalid predictions')
    return float(100-50*(np.abs(y-p).sum(0)/np.abs(y).sum(0)).sum())
def close(a,b):
    if not np.isclose(a,b,atol=1e-10,rtol=0):raise ValueError(f'Mismatch {a} {b}')
def main():
    m=read(HERE/'EVIDENCE_MANIFEST.json')
    for path,digest in m['files'].items():
        if sha(HERE/path)!=digest:raise ValueError('Archived bytes changed: '+path)
    report=read(HERE/'R22_RESULTS.json');pooled={}
    for fold in ('dev0','dev1'):
        run=HERE/'evidence'/fold;batch=read(run/'BATCH.json')
        with np.load(run/'MATCHED.npz') as a:
            if set(a['train'])&set(a['valid']):raise ValueError('Overlapping rows')
            for key in ('truth','baseline','stop_only','blend_loss'):pooled.setdefault(key,[]).append(a[key])
            for mode in ('baseline','stop_only','blend_loss'):close(score(a['truth'],a[mode]),report['folds'][fold]['metrics'][mode]['score'])
            for j in batch['jobs']:
                z=read(run/'jobs'/j['id']/'result.json')
                if z['proposal']!=j or sha(run/'jobs'/j['id']/'prediction.npz')!=z['prediction_sha256']:raise ValueError('Job contract changed')
    y=np.concatenate(pooled.pop('truth'));scores={k:score(y,np.concatenate(v)) for k,v in pooled.items()}
    for k,v in scores.items():close(v,report['metrics'][k]['score'])
    for mode in ('stop_only','blend_loss'):close(scores[mode]-scores['baseline'],report['delta_strong'][mode])
    close(scores['blend_loss']-scores['stop_only'],report['delta_stop_only'])
    print(scores);print('All compact evidence hashes and paired pooled metrics verified.')
if __name__=='__main__':main()

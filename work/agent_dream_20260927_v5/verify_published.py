"""Recompute published paired scores using only the compact evidence archive."""
from pathlib import Path
import hashlib
import json
import numpy as np
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def score(y,p):
    if y.shape!=p.shape or not np.isfinite(p).all() or (p<=0).any():raise ValueError('Invalid predictions')
    return float(100-50*(np.abs(y-p).sum(0)/np.abs(y).sum(0)).sum())
def close(a,b):
    if not np.isclose(a,b,atol=1e-10,rtol=0):raise ValueError(f'Score mismatch: {a} {b}')
def main():
    manifest=read(HERE/'EVIDENCE_MANIFEST.json')
    for path,digest in manifest['files'].items():
        if hashlib.sha256((HERE/path).read_bytes()).hexdigest()!=digest:raise ValueError('Archived evidence changed: '+path)
    for stage in ('r20','r21'):
        report=read(HERE/f'{stage.upper()}_RESULTS.json');pooled={}
        for fold in ('dev0','dev1'):
            path=HERE/'evidence'/fold/'MATCHED.npz' if stage=='r20' else HERE/'evidence/r21'/fold/'MATCHED.npz'
            with np.load(path) as a:
                if set(a['train']) & set(a['valid']):raise ValueError('Overlapping rows')
                for key in a.files:
                    if key not in ('train','valid'):pooled.setdefault(key,[]).append(a[key])
        y=np.concatenate(pooled.pop('truth'));scores={k:score(y,np.concatenate(v)) for k,v in pooled.items()}
        if stage=='r20':
            close(scores['baseline'],report['baseline']['score'])
            for name,row in report['pooled'].items():
                close(scores[name],row['metrics']['score'])
                close(scores[name]-scores[name+'_parent'],row['delta_parent'])
                close(scores[name]-scores['baseline'],row['delta_strong'])
        else:
            for name in ('baseline','candidate','parent'):close(scores[name],report['metrics'][name]['score'])
            close(scores['candidate']-scores['parent'],report['delta_parent'])
            close(scores['candidate']-scores['baseline'],report['delta_strong'])
        print(stage,scores)
    print('All archived hashes and matched pooled scores verified; no ignored caches needed.')

if __name__=='__main__':main()

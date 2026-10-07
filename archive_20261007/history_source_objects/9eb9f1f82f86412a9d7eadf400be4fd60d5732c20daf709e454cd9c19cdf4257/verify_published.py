"""Verify published evidence and recompute local scores without the training environment."""
import hashlib
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def score(y,p):
    if y.shape!=p.shape or not np.isfinite(p).all() or (p<=0).any():raise ValueError('Invalid predictions')
    return float(100-50*(abs(y-p).sum(0)/abs(y).sum(0)).sum())


def main():
    manifest=json.loads((HERE/'EVIDENCE_MANIFEST.json').read_text(encoding='utf-8'))
    for name,digest in manifest['files'].items():
        if hashlib.sha256((HERE/name).read_bytes()).hexdigest()!=digest:raise ValueError('Evidence changed: '+name)
    for stage in ('r17','r18','r19b'):
        report=json.loads((HERE/f'{stage.upper()}_RESULTS.json').read_text(encoding='utf-8'));parts={}
        for fold in ('dev0','dev1'):
            with np.load(HERE/'evidence'/stage/fold/'MATCHED.npz') as a:
                if set(a['train'])&set(a['valid']):raise ValueError('Overlapping train/validation rows')
                for k in a.files:
                    if k not in ('train','valid'):parts.setdefault(k,[]).append(a[k].copy())
        arrays={k:np.concatenate(v) for k,v in parts.items()};y=arrays.pop('truth')
        results={k:score(y,v) for k,v in arrays.items()}
        expected={'baseline':report['baseline']['score'],'oof_mix':report['candidate']['score']} if stage=='r19b' else {
            'baseline':report['pooled_baseline']['score'],**{k:v['metrics']['joint']['score'] for k,v in report['pooled'].items()}}
        if results!=expected:raise ValueError('Scores changed')
        print(stage,json.dumps(results))
    size_report=HERE/'R19B_SIZE_RESULTS.json'
    if size_report.exists():
        for row in json.loads(size_report.read_text(encoding='utf-8'))['rows']:
            with np.load(HERE/'evidence/r19b_size/jobs'/f"r19b_size_{row['size']}"/'MATCHED.npz') as a:
                if set(a['train'])&set(a['valid']):raise ValueError('Size fold overlap')
                results={name:score(a['truth'],a[key]) for name,key in [('baseline','baseline'),('candidate','prediction')]}
                if results!={k:row[k]['score'] for k in results}:raise ValueError('Size scores changed')
                print('size_'+row['size'],json.dumps(results))
    print('Published bytes and same-row local scores verified; no official-score assertion.')


if __name__=='__main__':main()

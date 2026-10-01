"""Join only FIT identities to the frozen official training CSVs.

Do not convert or retain labels of any row outside the requested FIT partition.
Workers receive a partition-restricted NPZ, never the full labeled CSV/dataset.
"""
import csv,hashlib
from pathlib import Path
import numpy as np
from common import read,sha,disjoint

PROTOCOL=Path(r'D:\AI+钢铁\research\context_dream_20261001\data\protocol.json')

def join_fit_iron(d,protocol=PROTOCOL):
    p=read(protocol);source=Path(p['source_data'])
    if p['target_names']!=['tap_iron','tap_time_len']:raise ValueError('Unknown official targets')
    for name,h in p['source_hashes'].items():
        if sha(source/name)!=h:raise ValueError('Official training CSV changed')
    ids=d['fit_ids'];wanted=set(ids.tolist())
    if len(wanted)!=len(ids):raise ValueError('Duplicate FIT identities')
    disjoint(ids,d['query_ids']);labels={};features={}
    with (source/'train_samples.csv').open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            identity=r['sample_id']
            if identity not in wanted:continue
            if identity in labels:raise ValueError('Duplicate selected official identity')
            labels[identity]=(float(r['tap_iron']),float(r['tap_time_len']),float(r['spout_no']))
    with (source/'train_features.csv').open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            identity=r['sample_id']
            if identity not in wanted:continue
            if identity in features:raise ValueError('Duplicate official feature identity')
            features[identity]=[labels[identity][2] if n=='spout_no' else float(r[n]) for n in p['feature_names']]
    if set(labels)!=wanted or set(features)!=wanted:raise ValueError('Missing official FIT identities')
    y=np.array([labels[i][1] for i in ids]);x=np.array([features[i] for i in ids]);iron=np.array([labels[i][0] for i in ids])
    if not np.allclose(y,d['fit_y'],rtol=0,atol=1e-10) or not np.allclose(x,d['fit_x'],rtol=0,atol=1e-10):raise ValueError('Official FIT feature/Time mapping differs')
    if not np.isfinite(iron).all() or (iron<=0).any():raise ValueError('Invalid official FIT Iron')
    d['fit_iron']=iron;lookup=dict(zip(ids,iron));d['aug_iron']=np.array([lookup[i] for i in d['aug_ids']])
    return {'source_hashes':p['source_hashes'],'protocol_sha256':sha(protocol),'fit_rows':len(ids),'aug_rows':len(d['aug_ids']),
            'FIT_id_sha256':hashlib.sha256('\n'.join(ids).encode()).hexdigest(),'FIT_time_max_mapping_error':float(np.max(np.abs(y-d['fit_y']))),
            'FIT_feature_max_mapping_error':float(np.max(np.abs(x-d['fit_x']))),'query_Iron_truth_read_or_retained':False,
            'query_Iron_field_absent':not any(k.startswith('query_') and 'iron' in k.lower() for k in d)}

# Exact-stage verified loader copied from audited next source; no training code.
from pathlib import Path
import hashlib
import json
import numpy as np
import torch

def verify_bytes(entry,kind):
    p=Path(entry[kind+'_path']);raw=p.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=entry[kind+'_sha256']:raise ValueError('Changed '+kind)
    return raw

def load_verified(config,x,query_x,names):
    entries=config.get('warm_entries');fit=config.get('fit_idx');query=config.get('query_idx')
    if entries is None or fit is None or query is None:raise ValueError('Stage exactrows and entries required')
    if len(fit)!=len(x) or len(query)!=len(query_x) or len(set(fit))!=len(fit) or len(set(query))!=len(query) or set(fit)&set(query):raise ValueError('Stage fit/query index mismatch')
    if len(entries)!=int(config['required_expert_count']):raise ValueError('Stored expert count differs; never call13 full19')
    if len({e['checkpoint_sha256'] for e in entries})!=len(entries):raise ValueError('Duplicate weights')
    checkpoints=[];sources=[];coeff=[];provenance=[]
    for entry in entries:
        metadata=json.loads(verify_bytes(entry,'metadata').decode('utf-8-sig'))
        if metadata.get('fit_idx')!=list(fit):raise ValueError('Ordered training rows differ')
        if metadata.get('evaluation_labels_used') is not False or metadata.get('fitted_full_data_model_loaded',False) or metadata.get('query_target_fields',False):raise ValueError('Query/deployment weights prohibited')
        if 'inner_train_global_idx' in metadata and 'inner_stop_global_idx' in metadata:
            inner=set(metadata['inner_train_global_idx']);stop=set(metadata['inner_stop_global_idx'])
            if inner&stop or inner|stop!=set(fit):raise ValueError('Warm epoch selection escaped its current fit')
        if metadata.get('source_sha256')!=entry['source_sha256'] or metadata.get('weights_sha256')!=entry['checkpoint_sha256']:raise ValueError('Metadata content binding differs')
        verify_bytes(entry,'checkpoint');source=verify_bytes(entry,'source').decode('utf-8-sig')
        checkpoint=torch.load(entry['checkpoint_path'],map_location='cpu',weights_only=True)
        if checkpoint['cols']!=[1]:raise ValueError('This module supports stored Time expert representations only')
        columns=[list(names).index(n) for n in checkpoint['recipe']['input_features']]
        raw=np.asarray(x,float)[:,columns]
        # Check original stage preprocessing against supplied official fit rows.
        expected_scale=np.where(raw.std(0)>1e-8,raw.std(0),1.)
        if not np.allclose(checkpoint['center'],raw.mean(0),rtol=1e-10,atol=1e-8) or not np.allclose(checkpoint['scale'],expected_scale,rtol=1e-10,atol=1e-8):raise ValueError('Checkpoint fit-input statistics differ')
        coefficient=float(entry['coefficient'])
        if not np.isfinite(coefficient) or coefficient<=0:raise ValueError('Positive stored-subset coefficients required')
        checkpoints.append(checkpoint);sources.append(source);coeff.append(coefficient)
        provenance.append({k:entry[k] for k in ('member_id','checkpoint_sha256','metadata_sha256','source_sha256')})
    coefficients=np.asarray(coeff,float);coefficients/=coefficients.sum()
    return checkpoints,sources,coefficients,provenance

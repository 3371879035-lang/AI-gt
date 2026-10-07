"""Closed FIT-label-only packet and portable complete-state digest."""
from __future__ import annotations
import copy
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import torch

PACKET_KEYS = {'schema', 'scope', 'fit_x22', 'fit_y_physical', 'query_x22',
               'fit_ids', 'query_ids', 'feature_names', 'target_names',
               'transforms', 'provenance', 'query_truth_physically_absent'}
METHODS = ('nca_full', 'nca_sns50', 'tabm_mini_deepen')
PROTOCOL = {'initialization': 'cold', 'minimum_updates': 6000,
            'segment_targets': [6000, 12000, 20000],
            'checkpoint_steps': [0, 500, 2000, 6000, 12000, 20000]}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def hash_text_ids(ids):
    return hashlib.sha256('\n'.join(ids).encode('utf-8')).hexdigest()

def tensor_sha(value):
    value = value.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(str(value.dtype).encode()); h.update(str(tuple(value.shape)).encode())
    h.update(value.numpy().tobytes())
    return h.hexdigest()

def cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(v) for v in value)
    return copy.deepcopy(value)

def tree_hash(value):
    h = hashlib.sha256()
    def add(v):
        if torch.is_tensor(v):
            a = v.detach().cpu().contiguous().numpy()
            h.update(b'T'+str(a.dtype).encode()+repr(a.shape).encode()+a.tobytes())
        elif isinstance(v, np.ndarray):
            a = np.ascontiguousarray(v)
            h.update(b'N'+str(a.dtype).encode()+repr(a.shape).encode()+a.tobytes())
        elif isinstance(v, dict):
            h.update(b'D')
            for k in sorted(v, key=lambda x: (type(x).__name__, repr(x))):
                add(k); add(v[k])
        elif isinstance(v, (tuple, list)):
            h.update(b'U' if isinstance(v, tuple) else b'L')
            for item in v: add(item)
        else:
            h.update(type(v).__name__.encode()+repr(v).encode()+b';')
    add(value)
    return h.hexdigest()

def write_new(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    return sha(path)

def atomic_torch_save(path, value):
    path = Path(path)
    require(not path.exists(), 'Saved artifact already exists')
    temporary = path.with_name(path.name+'.partial')
    require(not temporary.exists(), 'Partial artifact already exists')
    torch.save(cpu_tree(value), temporary)
    os.replace(temporary, path)
    return sha(path)

def validate_packet(p):
    require(isinstance(p, dict) and set(p) == PACKET_KEYS, 'Closed packet schema rejects extra fields')
    require(p['schema'] == 'model_dream_fit_packet_v1', 'Packet schema')
    require(p['scope'] == 'official_full_train_test' and len(p['fit_ids']) == 2754 and len(p['query_ids']) == 322, 'Explicit official full-FIT diagnostic scope only')
    require(p['query_truth_physically_absent'] is True, 'Query truth must be physically absent')
    f, q = p['fit_ids'], p['query_ids']
    require(isinstance(f, list) and isinstance(q, list) and all(isinstance(s, str) for s in f+q), 'Real ID lists')
    require(len(f) >= 4 and len(q) > 0 and len(set(f)) == len(f) and len(set(q)) == len(q)
            and not set(f).intersection(q), 'Unique disjoint actual IDs')
    require(len(p['feature_names']) == 21 and len(set(p['feature_names'])) == 21
            and p['target_names'] == ['tap_iron', 'tap_time_len']
            and not set(p['feature_names']).intersection(p['target_names']), 'Label-free 21 numeric fields')
    for key, shape in {'fit_x22': (len(f),22), 'query_x22': (len(q),22),
                       'fit_y_physical': (len(f),2)}.items():
        a = p[key]
        require(torch.is_tensor(a) and a.dtype == torch.float64 and a.device.type == 'cpu'
                and tuple(a.shape) == shape and bool(torch.isfinite(a).all()), 'Finite CPU FP64 packet '+key)
    require(bool((p['fit_y_physical'] > 0).all()), 'Positive official FIT labels')
    for key in ('fit_x22','query_x22'):
        c = p[key][:,21]
        require(bool(((c==0)|(c==1)).all()), 'Nominal spout category 0/1')
    t = p['transforms']
    require(set(t) == {'feature_mean','feature_std','skipped_indices','numeric_clip','spout_encoding','FIT_only'}
            and t['FIT_only'] is True and t['numeric_clip'] == 8
            and t['spout_encoding'] == 'spout_no minus 1', 'Audited FIT transforms')
    for k in ('feature_mean','feature_std'):
        a = np.asarray(t[k], dtype=np.float64)
        require(a.shape == (21,) and np.isfinite(a).all()
                and (k != 'feature_std' or (a > 0).all()), 'FIT feature statistics')
    require(isinstance(t['skipped_indices'], list) and len(set(t['skipped_indices'])) == len(t['skipped_indices'])
            and all(type(i) is int and 0 <= i < 21 for i in t['skipped_indices']), 'Skipped field indices')
    v = p['provenance']
    require(set(v) == {'parent_packet_sha256','official_provenance_review_sha256','FIT_ids_sha256',
                       'FIT_x21_fp32_sha256','FIT_y_physical_sha256','legacy_state_discarded'}, 'Provenance fields')
    require(v['legacy_state_discarded'] is True, 'Cold initialization')
    for k in set(v)-{'legacy_state_discarded'}:
        require(isinstance(v[k], str) and len(v[k]) == 64 and set(v[k]) <= set('0123456789abcdef'), 'SHA binding '+k)
    require(hash_text_ids(f) == v['FIT_ids_sha256'], 'FIT ID order is immutable')
    a = np.ascontiguousarray(p['fit_x22'][:,:21].numpy(), dtype=np.float32)
    require(hashlib.sha256(a.tobytes()).hexdigest() == v['FIT_x21_fp32_sha256'], 'FIT feature identity')
    require(tensor_sha(p['fit_y_physical']) == v['FIT_y_physical_sha256'], 'FIT physical supervision identity')

def training_projection(p):
    return {k: p[k] for k in ('fit_x22','fit_y_physical','fit_ids','feature_names','target_names','transforms','provenance')}

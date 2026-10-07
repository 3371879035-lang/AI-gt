"""Strict physically separated fresh raw feature / FIT target / query packets."""
from __future__ import annotations
from pathlib import Path
import hashlib
import json
import torch

FIELDS=['air_volume','cold_air_press','hot_air_press','oxygen','hot_air_temp','coal_rate','humidity','gas_rate','furnace_top_press','upper_press_diff','lower_press_diff','total_press_diff','air_press_ratio','furnace_top_temp_avg','air_speed','furnace_throat_temp','pig','all_quality','consumption','fuel_rate','coke_rate','spout_no']
COORDINATES={'numeric':'fresh_official_raw_float64','spout':'spout_no_minus_1',
 'clipping':None,'prefit_scaling':None,'model_normalization':'new_FIT_mean_population_std_constant_scale1'}
FEATURE_KEYS={'schema','scope','fit_ids','raw_fit_x22','feature_names','coordinate_contract','ordered_ids_sha256','tensor_sha256','provenance'}
TARGET_KEYS={'schema','scope','fit_ids','fit_y_physical','target_names','ordered_ids_sha256','tensor_sha256','provenance'}
QUERY_KEYS={'schema','scope','query_ids','raw_query_x22','feature_names','coordinate_contract','ordered_ids_sha256','tensor_sha256','provenance'}

def require(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ids_sha(ids):return hashlib.sha256('\n'.join(ids).encode('utf-8')).hexdigest()
def tensor_sha(x):
    a=x.detach().cpu().contiguous().numpy()
    return hashlib.sha256(str(a.dtype).encode()+repr(a.shape).encode()+a.tobytes()).hexdigest()
def write_new(p,value):
    p=Path(p);require(not p.exists(),'Refuse overwrite '+str(p));p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as stream:json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')
    return sha(p)
def save_new(p,value):
    p=Path(p);require(not p.exists(),'Refuse overwrite '+str(p));p.parent.mkdir(parents=True,exist_ok=True)
    torch.save(value,p);return sha(p)
def validate(p,kind):
    schemas={'features':'feature_SSL_raw_FIT_packet_v1','targets':'feature_head_FIT_target_packet_v1','query':'feature_saved_query_features_v1'}
    keys={'features':FEATURE_KEYS,'targets':TARGET_KEYS,'query':QUERY_KEYS}
    require(kind in keys and isinstance(p,dict) and set(p)==keys[kind],'Strict separate packet keys '+kind)
    require(p['schema']==schemas[kind] and p['scope'] in [f'repeat_f{i}_inner' for i in range(3)],'Scientific raw packet schema/scope')
    idkey='query_ids' if kind=='query' else 'fit_ids'
    ids=p[idkey];count=368 if kind=='query' else 1468
    require(isinstance(ids,list) and len(ids)==count and len(set(ids))==count and all(isinstance(s,str) and s and '\n' not in s for s in ids),'Actual unique ordered scoped IDs')
    require(ids_sha(ids)==p['ordered_ids_sha256'],'Ordered IDs changed')
    name={'features':'raw_fit_x22','targets':'fit_y_physical','query':'raw_query_x22'}[kind]
    x=p[name];width=2 if kind=='targets' else 22
    require(torch.is_tensor(x) and x.device.type=='cpu' and x.dtype==torch.float64 and tuple(x.shape)==(count,width) and bool(torch.isfinite(x).all()),'Finite CPU float64 '+name)
    require(tensor_sha(x)==p['tensor_sha256'],'Tensor identity '+name)
    if kind=='targets':require(p['target_names']==['tap_iron','tap_time_len'] and bool((x>0).all()),'Positive literal FIT physical labels')
    else:
        require(p['feature_names']==FIELDS and p['coordinate_contract']==COORDINATES,'Fresh RAW coordinates, never inverse-clipped legacy features')
        require(bool(((x[:,21]==0)|(x[:,21]==1)).all()),'Whole nominal category 0/1')
    require(isinstance(p['provenance'],dict) and p['provenance'].get('query_targets_parsed') is False and p['provenance'].get('original689_features_or_targets_parsed') is False,'Isolation provenance')
    return p

def load(p,expected_sha,kind):
    p=Path(p);require(p.is_file() and not p.is_symlink(),'Physical immutable packet file')
    require(sha(p)==expected_sha,'Actual packet bytes binding')
    return validate(torch.load(p,map_location='cpu',weights_only=True),kind)

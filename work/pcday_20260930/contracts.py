"""Daytime continuation: immutable parent evidence and strict 19:00 stop."""
from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, os, importlib.util
import numpy as np
DEADLINE='2026-09-30T19:00:00+08:00'
LAST_NEW='2026-09-30T18:00:00+08:00'
SOURCE_RUN=36594521963
GROUPS=[['cold_air_press','hot_air_press','furnace_top_press','upper_press_diff','lower_press_diff','total_press_diff','air_press_ratio'],['hot_air_temp','furnace_top_temp_avg','furnace_throat_temp','air_speed'],['pig','all_quality','consumption','fuel_rate','coke_rate','coal_rate','gas_rate','humidity'],['air_volume','oxygen','spout_no']]
TARGETS=['tap_iron','tap_time_len']

def check_time(now=None, *, new=False):
    current=datetime.now(timezone.utc) if now is None else datetime.fromisoformat(now)
    if current.tzinfo is None:raise ValueError('timezone required')
    return current<datetime.fromisoformat(LAST_NEW if new else DEADLINE)

def guard():
    if not check_time():raise TimeoutError('User 19:00 deadline reached')

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.partial')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,path)

def validate_rows(fit,query):
    a,b=list(map(int,fit)),list(map(int,query))
    if not a or not b or len(set(a))!=len(a) or len(set(b))!=len(b) or set(a)&set(b):raise ValueError('Leaking or duplicate rows')
    if min(a+b)<0 or max(a+b)>=2754:raise ValueError('Dataset row out of bounds')

def compose(parent,time):
    parent=np.asarray(parent,dtype=float);time=np.asarray(time,dtype=float)
    if parent.ndim!=2 or parent.shape[1]!=2 or time.shape!=(len(parent),):raise ValueError('Prediction shape')
    if not np.isfinite(parent).all() or not np.isfinite(time).all() or (parent<=0).any() or (time<=0).any():raise ValueError('Invalid predictions')
    out=parent.copy();out[:,1]=time
    assert np.array_equal(out[:,0],parent[:,0]);return out

def metric(y,p):
    y,p=np.asarray(y,float),np.asarray(p,float)
    if y.shape!=p.shape or y.ndim!=2 or y.shape[1]!=2 or not np.isfinite(p).all():raise ValueError('Metric shape')
    ae=np.abs(y-p).sum(0);den=np.abs(y).sum(0);w=ae/den
    return dict(score=float(max(0,100-50*w.sum())),wmape_iron=float(w[0]),wmape_time=float(w[1]),absolute_error_sum=ae.tolist(),label_sum=den.tolist(),n=len(y))

def load_data(repo,manifest):
    v20=Path(repo)/'work/v20y_final_20260926'
    for name,digest in manifest['identity']['data_hashes'].items():
        if sha(v20/'data'/name)!=digest:raise ValueError('Training data hash mismatch')
    sp=importlib.util.spec_from_file_location('_pcday_core',v20/'core.py');core=importlib.util.module_from_spec(sp);sp.loader.exec_module(core)
    d=core.read_train(v20/'data');names=list(core.ALL_FEATURES)
    if len(d)!=2754:raise ValueError('Wrong dataset')
    x=d[names].to_numpy(float);y=d[TARGETS].to_numpy(float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Unexpected nonfinite data')
    groups=[[names.index(n) for n in g] for g in GROUPS]
    return x,y,groups,names

def load_pack(artifact,fold):
    root=Path(artifact)/'cache'/fold;m=read(root/'MANIFEST.json');meta=read(root/'PACK.json')
    if meta['context']!=m['key'] or sha(root/'PACK.npz')!=meta['sha256']:raise ValueError('Parent pack corrupted')
    with np.load(root/'PACK.npz',allow_pickle=False) as z:pack={k:z[k].copy() for k in z.files}
    s=m['identity']['splits'];validate_rows(s['train'],s['valid']);validate_rows(s['inner_train'],s['inner_stop'])
    for k in ('train','valid','inner_train','inner_stop'):
        if pack[k].tolist()!=s[k]:raise ValueError('Parent index mismatch')
    for k in ('train','valid','inner_train','inner_stop'):
        p=pack['parent_'+k]
        if p.shape!=(len(pack[k]),2) or not np.isfinite(p).all() or (p<=0).any():raise ValueError('Parent values')
    components={k:np.full((len(pack[k]),7),np.nan) for k in ('train','valid','inner_train','inner_stop')}
    roles={'full_oof':'train','inner_oof':'inner_train','outer':'valid','inner_stop':'inner_stop'}
    lookup={k:{row:i for i,row in enumerate(pack[k])} for k in components};seen={k:set() for k in components}
    for job in s['jobs']:
        role=job['role'];target=roles[role];validate_rows(job['fit'],job['query'])
        if not set(job['fit'])<=set(pack['train']):raise ValueError('Parent fitted outside outer training')
        if role in ('inner_oof','inner_stop') and not set(job['fit'])<=set(pack['inner_train']):raise ValueError('Inner-stop label leakage')
        folder=root/'results'/f"{role}_{job['index']}";receipt=read(folder/'DONE.json')
        if receipt['task']['context']!=m['key'] or sha(folder/'predictions.npz')!=receipt['prediction_sha256']:raise ValueError('Parent component receipt')
        with np.load(folder/'predictions.npz',allow_pickle=False) as z:
            if z['fit'].tolist()!=job['fit'] or z['query'].tolist()!=job['query']:raise ValueError('Parent component rows')
            c=np.column_stack([.75*z['v20y'][:,1]+.25*z['residual'][:,1],z['experts']])
            reconstructed=.5*c[:,0]+.5*c[:,1:].mean(1)
            if not np.allclose(reconstructed,z['parent'][:,1],atol=1e-12,rtol=0):raise ValueError('Raw MDV2 mistaken for final blend')
            q=job['query']
            if seen[target]&set(q):raise ValueError('Duplicate OOF assignment')
            components[target][[lookup[target][r] for r in q]]=c;seen[target].update(q)
    for k,c in components.items():
        if not np.isfinite(c).all() or (c<=0).any():raise ValueError('Incomplete component OOF')
        if not np.allclose(.5*c[:,0]+.5*c[:,1:].mean(1),pack['parent_'+k][:,1],atol=1e-12,rtol=0):raise ValueError('Component assembly mismatch')
    return pack,components,m

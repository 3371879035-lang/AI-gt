"""Immutable local-study contracts. Official scores are not an optimization input."""
from __future__ import annotations
from datetime import datetime, timezone
import hashlib,json,os
from pathlib import Path
import numpy as np
from sklearn.model_selection import KFold,train_test_split
DEADLINE='2026-09-30T08:00:00+08:00'
LAST_NEW='2026-09-30T06:30:00+08:00'
SEEDS=(260927,260928,260931,260932,260933,260934)
TARGETS=['tap_iron','tap_time_len']

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def ahash(a):
    a=np.ascontiguousarray(a)
    if a.dtype.hasobject:raise ValueError('Object arrays forbidden')
    return hashlib.sha256(str((a.dtype.str,a.shape)).encode()+a.tobytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+f'.{os.getpid()}.partial')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,p)
def compose(parent,column,scope):
    p=np.asarray(parent);c=np.asarray(column)
    if p.ndim!=2 or p.shape[1]!=2 or c.shape!=(len(p),) or scope not in ('iron','time'):
        raise ValueError('Invalid prediction shape or scope')
    if not np.isfinite(p).all() or not np.isfinite(c).all() or (p<=0).any() or (c<=0).any():raise ValueError('Invalid prediction')
    out=p.copy();j=0 if scope=='iron' else 1;out[:,j]=c
    assert np.array_equal(out[:,1-j],p[:,1-j]);return out

def parent_splits(train,valid,seed):
    tr=np.asarray(train,dtype=int);va=np.asarray(valid,dtype=int)
    if len(tr)<45 or len(set(tr))!=len(tr) or len(set(va))!=len(va) or set(tr)&set(va):raise ValueError('Invalid outer split')
    it,st=train_test_split(tr,test_size=.2,random_state=seed)
    jobs=[]
    def add(role,i,fit,query):jobs.append(dict(role=role,index=i,fit=list(map(int,fit)),query=list(map(int,query))))
    add('outer',0,tr,va);add('inner_stop',0,it,st)
    for role,rows in [('full_oof',tr),('inner_oof',it)]:
        for k,(a,b) in enumerate(KFold(3,shuffle=True,random_state=seed+1).split(rows)):add(role,k,rows[a],rows[b])
    return dict(train=tr.tolist(),valid=va.tolist(),inner_train=it.tolist(),inner_stop=st.tolist(),jobs=jobs)

def allowed_to_start(now=None):
    now=datetime.now(timezone.utc) if now is None else datetime.fromisoformat(now)
    return now<datetime.fromisoformat(LAST_NEW)
def before_deadline():return datetime.now(timezone.utc)<datetime.fromisoformat(DEADLINE)
def metrics(y,p):
    y,p=np.asarray(y,float),np.asarray(p,float)
    if y.shape!=p.shape or y.ndim!=2 or y.shape[1]!=2 or not np.isfinite(p).all():raise ValueError('Metric shape')
    w=np.abs(y-p).sum(0)/np.abs(y).sum(0)
    return dict(score=float(max(0,100-50*w.sum())),wmape_iron=float(w[0]),wmape_time=float(w[1]),n=len(y))

def replay(records,budget):
    """Sequential realized-job replay, NOT a simulator for unseen code or concurrency."""
    spent=0.;done=[];best=None
    for r in records:
        if r.get('delta') is None:continue
        cost=float(r['seconds'])
        if spent+cost>budget:break
        spent+=cost;done.append(r['id']);best=float(r['delta']) if best is None else max(best,float(r['delta']))
    return dict(completed=done,seconds=spent,best_delta=best,unknown_is_not_zero=True)

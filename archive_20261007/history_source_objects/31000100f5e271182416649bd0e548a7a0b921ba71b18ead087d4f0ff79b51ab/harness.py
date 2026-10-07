"""Read-only-source cold-reproduction adapter; no hyperparameter search."""
from __future__ import annotations
import os
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_k]='1'
import json,hashlib,sys,time,traceback,importlib.util,warnings
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
REPO=Path(os.environ.get('AI_GT_REPO',str(ROOT.parent/'repo'))).resolve()
OUT=Path(os.environ.get('AI_GT_REPRO_OUT',str(ROOT/'runs'))).resolve()
def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,j):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(j,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x))+'\n',encoding='utf-8')
def score(y,p):
    y,p=np.asarray(y,float),np.asarray(p,float)
    if y.ndim!=2 or y.shape[1]!=2 or p.shape!=y.shape or not np.isfinite(y).all() or not np.isfinite(p).all() or (p<=0).any() or (y<=0).any(): raise ValueError('Invalid metric arrays')
    w=np.abs(y-p).sum(0)/np.abs(y).sum(0)
    return dict(score=float(100-50*w.sum()),wmape_iron=float(w[0]),wmape_time=float(w[1]),n=len(y))
def deploy(raw,champion,mdv2,scope):
    raw,champion,mdv2=[np.asarray(x,float) for x in (raw,champion,mdv2)]
    if raw.shape!=champion.shape or raw.shape!=mdv2.shape:raise ValueError('Shape mismatch')
    pred=champion.copy()
    if scope=='time':pred[:,1]=.5*mdv2[:,1]+.5*raw[:,1]
    elif scope=='iron':pred[:,0]=raw[:,0]
    elif scope=='both':pred=raw.copy()
    elif scope=='full_time':pred[:,1]=raw[:,1]
    else:raise ValueError('Unknown scope')
    if not np.isfinite(pred).all() or (pred<=0).any():raise ValueError('Invalid deployment')
    return pred

def validate_split(train,valid,n):
    for a in (train,valid):
        if len(set(a))!=len(a) or any(type(x) is not int or x<0 or x>=n for x in a):raise ValueError('Invalid row indices')
    if set(train)&set(valid):raise ValueError('Train/eval overlap')
def task_key(t):
    fields={k:t.get(k) for k in ['source_sha','module_path','recipe','train','valid','seed','kind']}
    return hashlib.sha256(json.dumps(fields,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()[:20]
def previously_submitted(pred,old_predictions):
    return any(a.shape==pred.shape and np.allclose(a,pred,atol=1e-8,rtol=0) for a in old_predictions)
def load(path):
    path=Path(path).resolve();key='_repro_'+hashlib.sha256(str(path).encode()).hexdigest()[:14]
    if key not in sys.modules:
        spec=importlib.util.spec_from_file_location(key,path);m=importlib.util.module_from_spec(spec);sys.modules[key]=m;spec.loader.exec_module(m)
    return sys.modules[key]
def json_meta(x):
    if isinstance(x,np.ndarray):return dict(array_shape=list(x.shape),dtype=str(x.dtype))
    if isinstance(x,dict):return {str(k):json_meta(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [json_meta(v) for v in x]
    if isinstance(x,np.generic):return x.item()
    return x

def train_task(task_path):
    from threadpoolctl import threadpool_limits
    t=read(task_path);out=OUT/t['key'];out.mkdir(parents=True,exist_ok=False)
    start=time.time();result=dict(task=t,started_at=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),status='running')
    try:
        sys.path.insert(0,str(REPO/'work/v20y_final_20260926'))
        import core
        data=core.read_train(REPO/'work/v20y_final_20260926/data');names=list(core.ALL_FEATURES)
        x=data[names].to_numpy(float);y=data[['tap_iron','tap_time_len']].to_numpy(float)
        validate_split(t['train'],t['valid'],len(data));tr=np.asarray(t['train'],int);va=np.asarray(t['valid'],int)
        source=REPO/t['module_path']
        if digest(source)!=t['source_sha']:raise ValueError('Source changed')
        with warnings.catch_warnings(record=True) as caught,threadpool_limits(limits=1):
            warnings.simplefilter('always')
            m=load(source)
            if t.get('kind')=='v20y':
                model=m.V20Y().fit(data.iloc[tr].copy());pred=model.predict(data.iloc[va].drop(columns=['tap_iron','tap_time_len']));meta={}
            else:
                pred,meta=m.fit_predict(t['recipe'],x[tr],y[tr],x[va],seed=t['seed'],feature_names=names)
            result['warnings']=[str(w.message) for w in caught]
        if digest(source)!=t['source_sha']:raise ValueError('Source changed during fit')
        arrays=dict(train=tr,valid=va,raw=pred)
        arrays.update({k:v for k,v in meta.items() if isinstance(v,np.ndarray)})
        np.savez_compressed(out/'prediction.npz',**arrays)
        result.update(status='completed',raw_metrics=score(y[va],pred),meta=json_meta(meta),prediction_sha256=digest(out/'prediction.npz'))
        original=t.get('original_prediction')
        if original and (REPO/original).exists():
            with np.load(REPO/original,allow_pickle=False) as a:
                if 'raw' in a and a['raw'].shape==np.asarray(pred).shape:
                    d=np.abs(np.asarray(pred)-a['raw']);result['historical_comparison']=dict(max_abs=float(d.max()),mean_abs=float(d.mean()),per_target_max=d.max(0).tolist(),same_1e8=bool(np.allclose(pred,a['raw'],atol=1e-8,rtol=0)),same_5e6_relative=bool(np.allclose(pred,a['raw'],atol=1e-8,rtol=5e-6)))
    except BaseException as e:
        result.update(status='failed',exception_type=type(e).__name__,error=traceback.format_exc())
    result.update(seconds=time.time()-start,finished_at=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    write(out/'result.json',result);print(t.get('label',t['key']),result['status'],round(result['seconds'],2),result.get('historical_comparison',{}),flush=True)
    return result['status']=='completed'
if __name__=='__main__':
    sys.exit(0 if train_task(sys.argv[1]) else 1)

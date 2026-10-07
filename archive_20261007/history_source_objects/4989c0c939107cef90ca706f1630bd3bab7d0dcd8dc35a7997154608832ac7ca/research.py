"""Same-validation nested-size sensitivity. Every component is refit; no old caches."""
from __future__ import annotations
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback
from datetime import datetime,timezone

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
RUN=HERE/'runs/sensitivity0'
WORK=HERE.parent
DATA=WORK/'v20y_final_20260926/data'
CONTRACT=WORK/'agent_dream_20260927/EVAL_CONTRACT.json'
TARGETS=['tap_iron','tap_time_len']
def now(): return datetime.now(timezone.utc).isoformat()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix('.partial');t.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');t.replace(p)
def load(name,p):
    if name not in sys.modules:
        s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m)
    return sys.modules[name]
def verify(hashes):
    for p,h in hashes.items():
        if sha(REPO/p)!=h: raise ValueError('Frozen file changed: '+p)
def rows_for_size(fold,size):
    full,small,valid=map(list,(fold['train'],fold['nested_small_train'],fold['valid']))
    if size not in ('small','full') or not set(small)<set(full) or set(full)&set(valid): raise ValueError('Invalid size contract')
    if any(len(x)!=len(set(x)) or not x for x in (full,small,valid)): raise ValueError('Duplicate/empty rows')
    return (small if size=='small' else full),valid
def mdv2_map(parent,residual):
    import numpy as np
    b=np.array(parent,float,copy=True);b[:,1]=.75*b[:,1]+.25*np.asarray(residual)[:,1];return b
def deploy(base,expert):
    import numpy as np
    b=np.array(base,float,copy=True);b[:,1]=.5*b[:,1]+.5*np.asarray(expert)[:,1];return b
def fresh_mdv2(data,tr,va,names,recipe,main_class,residual_fit):
    main=main_class().fit(data.iloc[tr].copy())
    parent=main.predict(data.iloc[va].drop(columns=TARGETS))
    raw,meta=residual_fit(recipe,data.iloc[tr][names].to_numpy(float),data.iloc[tr][TARGETS].to_numpy(float),
                          data.iloc[va][names].to_numpy(float),seed=260926,feature_names=names)
    return mdv2_map(parent,raw),meta
def metric(y,p):
    import numpy as np
    if y.shape!=p.shape or not np.isfinite(p).all() or (p<=0).any(): raise ValueError('Invalid prediction')
    w=np.abs(y-p).sum(0)/np.abs(y).sum(0)
    return dict(score=float(100-50*w.sum()),wmape_iron=float(w[0]),wmape_time=float(w[1]))
def clean(v):
    import numpy as np
    if isinstance(v,dict): return {k:clean(w) for k,w in v.items() if not isinstance(w,np.ndarray)}
    if isinstance(v,(list,tuple)): return [clean(w) for w in v]
    if isinstance(v,np.generic): return v.item()
    return v
def freeze():
    if (RUN/'BATCH.json').exists(): raise FileExistsError('Batch exists')
    contract=read(CONTRACT);f=next(f for f in contract['folds'] if f['id']=='sensitivity0')
    for size in ('small','full'): rows_for_size(f,size)
    dirs=['v20y_final_20260926','massdream_rrsi_v2_20260926','v16_pressure_cross_target_20260924',
          'structural_dream_20260927_r07_crossfit','structural_dream_20260927_r08_honest',
          'structural_dream_20260927_r09_verify','feedback_dream_20260927','structural_dream_20260927_r03_confirm']
    source=list(HERE.glob('*.py'))+[p for d in dirs for p in (WORK/d).glob('*.py')]
    paths=[CONTRACT,REPO/'CURRENT_BEST.json',WORK/'structural_dream_20260927_r03_submission/MANIFEST.json',
           WORK/'structural_dream_20260927_r09_verify/CANDIDATES.json',
           WORK/'massdream_rrsi_v2_20260926/runs/cpu_v2_01/jobs/r02_1_6520a7e7ad0e/result.json']+list(DATA.glob('train_*.csv'))
    hashes={p.relative_to(REPO).as_posix().replace('_stage/', 'work/', 1):sha(p) for p in source+paths}
    for p,h in contract['input_sha256'].items():
        if sha(REPO/p)!=h: raise ValueError('Data contract mismatch '+p)
    product=read(paths[2])['recipe']
    r09=next(c['recipe'] for c in read(paths[3]) if c['recipe']['verification_mode']=='fixed_transfer')
    residual=read(paths[4])['recipe']
    protocol=dict(created_at=now(),fold=f,seeds=[260927,260928],source_and_input_sha256=hashes,
                  product=product,r09=r09,residual=residual,data_role='reused official training rows',
                  purpose='nested training-size sensitivity; not held-out confirmation',
                  competition_data_read=False,all_components_refit=True,official_score=None)
    write(RUN/'PROTOCOL.json',protocol)
    jobs=[]
    for size in ('small','full'):
        job=dict(id='r14_scale_'+size,size=size,protocol_sha256=sha(RUN/'PROTOCOL.json'))
        path=RUN/'queue'/f"{job['id']}.json";write(path,job)
        jobs.append(dict(id=job['id'],command=[r'D:\python\python.exe',str(HERE/'research.py'),'worker',str(path)],
                         cwd=str(REPO),threads=1,estimate_gib=2.,resource_group='fresh_pipeline_size'))
    batch=dict(created_at=now(),scheduler_jobs=jobs,protocol_sha256=sha(RUN/'PROTOCOL.json'))
    write(RUN/'BATCH.json',batch);return batch
def worker(path):
    import numpy as np
    import psutil
    from threadpoolctl import threadpool_limits
    job=read(path);out=RUN/'jobs'/job['id']
    if out.exists(): raise FileExistsError('Job already has output')
    out.mkdir(parents=True)
    record=dict(id=job['id'],proposal=job,started_at=now(),status='running',official_score=None)
    start=time.perf_counter()
    try:
        protocol=read(RUN/'PROTOCOL.json')
        if sha(RUN/'PROTOCOL.json')!=job['protocol_sha256']: raise ValueError('Protocol changed')
        verify(protocol['source_and_input_sha256'])
        sys.path.insert(0,str(DATA.parent));import core
        from v20y_model import V20Y
        learners=load('_scale_residual',WORK/'massdream_rrsi_v2_20260926/learners.py')
        product=load('_scale_product',WORK/'structural_dream_20260927_r03_confirm/distribution.py')
        r09=load('_scale_r09',WORK/'structural_dream_20260927_r09_verify/neural.py')
        data=core.read_train(DATA);tr,va=rows_for_size(protocol['fold'],job['size']);names=core.ALL_FEATURES
        x=data[names].to_numpy(float);y=data[TARGETS].to_numpy(float)
        with threadpool_limits(limits=1):
            base,base_meta=fresh_mdv2(data,tr,va,names,protocol['residual'],V20Y,learners.fit_predict)
            arrays=dict(train=np.array(tr),valid=np.array(va),mdv2=base)
            record.update(train_rows=len(tr),valid_rows=len(va),mdv2=clean(base_meta),experts=[])
            for seed in protocol['seeds']:
                for kind,module in [('product',product),('r09',r09)]:
                    raw,meta=module.fit_predict(protocol[kind],x[tr],y[tr],x[va],seed=seed,feature_names=names)
                    arrays[f'{kind}_{seed}']=raw
                    record['experts'].append(dict(kind=kind,seed=seed,learner=clean(meta)))
                    write(out/'progress.json',dict(phase=kind,seed=seed,completed_at=now()))
        # Persist predictions before labels enter scoring.
        np.savez_compressed(out/'prediction.npz',**arrays)
        record['rows']=[]
        for seed in protocol['seeds']+['mean']:
            ps={k:(np.mean([arrays[f'{k}_{s}'] for s in protocol['seeds']],0) if seed=='mean' else arrays[f'{k}_{seed}']) for k in ('product','r09')}
            ms={k:metric(y[va],deploy(base,p)) for k,p in ps.items()}
            record['rows'].append(dict(seed=seed,**ms,paired_delta=ms['r09']['score']-ms['product']['score']))
        record.update(status='completed',prediction_sha256=sha(out/'prediction.npz'),mdv2_metrics=metric(y[va],base),
                      train_ids_sha256=hashlib.sha256(data.iloc[tr].sample_id.to_json().encode()).hexdigest(),
                      valid_ids_sha256=hashlib.sha256(data.iloc[va].sample_id.to_json().encode()).hexdigest())
        verify(protocol['source_and_input_sha256'])
    except Exception: record.update(status='failed',error=traceback.format_exc())
    mem=psutil.Process().memory_info();record.update(seconds=time.perf_counter()-start,completed_at=now(),peak_rss_bytes=getattr(mem,'peak_wset',mem.rss))
    write(out/'result.json',record)
    print(json.dumps({k:record[k] for k in ('id','status','seconds')}),flush=True)
    return 0 if record['status']=='completed' else 1
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['freeze','worker']);p.add_argument('path',nargs='?');a=p.parse_args()
    if a.action=='worker': sys.exit(worker(a.path))
    print(json.dumps(freeze()))

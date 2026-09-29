"""Build honest nested six-seed T2 recipe proxies, not bitwise T2 reproductions."""
from __future__ import annotations
import os
for _k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_k]='1'
import argparse,hashlib,importlib.util,json,sys,time,subprocess,traceback
from pathlib import Path
import numpy as np
import psutil
from threadpoolctl import threadpool_limits
from contracts import SEEDS,TARGETS,sha,ahash,read,write,parent_splits,before_deadline
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
V20=REPO/'work/v20y_final_20260926'
PRODUCT=REPO/'work/structural_dream_20260927_r03_confirm/distribution.py'
RESIDUAL=REPO/'work/massdream_rrsi_v2_20260926/learners.py'
CACHE=HERE/'cache'

def load(name,path):
    if name in sys.modules:
        if Path(sys.modules[name].__file__).resolve()!=Path(path).resolve():raise ValueError('Module origin mismatch')
        return sys.modules[name]
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

def data():
    sys.path.insert(0,str(V20));c=load('core',V20/'core.py')
    d=c.read_train(V20/'data')
    if len(d)!=2754:raise ValueError('Wrong dataset')
    return d,list(c.ALL_FEATURES)

def assemble_parent(base,raw,experts):
    if base.shape!=raw.shape or base.shape[1]!=2 or experts.shape!=(len(base),6):raise ValueError('Parent component shape')
    out=base.copy();md=.75*base[:,1]+.25*raw[:,1]
    out[:,1]=.5*md+.5*experts.mean(1)
    if not np.isfinite(out).all() or (out<=0).any():raise ValueError('Invalid parent')
    return out

def validate_task(t):
    a,b=t['fit'],t['query']
    if not a or not b or len(set(a))!=len(a) or len(set(b))!=len(b) or set(a)&set(b):raise ValueError('Parent leakage or duplicates')
    if min(a+b)<0 or max(a+b)>=2754:raise ValueError('Out-of-range row')

def identity():
    sources=[PRODUCT,RESIDUAL]+list(V20.glob('*.py'))
    versions={}
    import importlib.metadata
    for n in ('numpy','pandas','scipy','scikit-learn','torch','catboost'):versions[n]=importlib.metadata.version(n)
    product_recipe=read(REPO/'work/structural_dream_20260927_r03_submission/MANIFEST.json')['recipe']
    residual_recipe=read(REPO/'work/massdream_rrsi_v2_20260926/submissions/MDV2_TimeResidual_20260926/CANDIDATE.json')['recipe']
    if residual_recipe['mix']!=.25:raise ValueError('Unexpected MDV2 composition')
    return dict(model_sources={str(p.relative_to(REPO)):sha(p) for p in sources},data_hashes={p.name:sha(p) for p in (V20/'data').glob('train_*.csv')},versions=versions,product=product_recipe,residual=residual_recipe,seeds=list(SEEDS),mdv2_seed=260926,split_seed=260927,split_contract_sha256=sha(HERE/'contracts.py'))

def freeze(fold):
    protocol=read(REPO/f'work/agent_dream_20260927_v4/evidence/r19b/{fold}/PROTOCOL.json')['fold']
    splits=parent_splits(protocol['train'],protocol['valid'],260927)
    ident=identity();ident.update(fold=fold,splits=splits)
    key=hashlib.sha256(json.dumps(ident,sort_keys=True).encode()).hexdigest()
    root=CACHE/fold;root.mkdir(parents=True,exist_ok=True)
    mp=root/'MANIFEST.json'
    if mp.exists() and read(mp)['key']!=key:raise ValueError('Stale parent cache; use a distinct run folder')
    write(mp,dict(key=key,identity=ident,scope='Fresh matched research proxy; frozen official T2 remains separate'))
    jobs=[]
    for j in splits['jobs']:
        j=dict(j,id=f"{j['role']}_{j['index']}",fold=fold,context=key)
        validate_task(j);q=root/'jobs'/(j['id']+'.json');write(q,j);jobs.append(q)
    return root,jobs

def worker(path):
    t=read(path);validate_task(t)
    if not before_deadline():raise RuntimeError('Night deadline reached')
    root=CACHE/t['fold'];out=root/'results'/t['id'];out.mkdir(parents=True,exist_ok=True)
    m=read(root/'MANIFEST.json')
    if m['key']!=t['context']:raise ValueError('Parent context mismatch')
    # Check all source/data/version identities again in the executing worker.
    actual=identity()
    for k,v in actual.items():
        if m['identity'][k]!=v:raise ValueError('Parent identity drift: '+k)
    start=time.monotonic();d,names=data();tr,va=np.array(t['fit']),np.array(t['query'])
    x=d[names].to_numpy(float);y=d[TARGETS].to_numpy(float)
    model=load('v20y_model',V20/'v20y_model.py');res=load('_pcnight_residual',RESIDUAL);prod=load('_pcnight_product',PRODUCT)
    with threadpool_limits(limits=1):
        b=model.V20Y().fit(d.iloc[tr]).predict(d.iloc[va]);print('V20Y done',t['id'],flush=True)
        r,rm=res.fit_predict(actual['residual'],x[tr],y[tr],x[va],seed=260926,feature_names=names);print('MDV2 residual done',t['id'],flush=True)
        columns=[];epochs=[]
        for seed in SEEDS:
            p,pm=prod.fit_predict(actual['product'],x[tr],y[tr],x[va],seed=seed,feature_names=names)
            columns.append(p[:,1]);epochs.append(pm.get('selected_epochs'));print('Product done',t['id'],seed,flush=True)
    experts=np.column_stack(columns);parent=assemble_parent(b,r,experts)
    np.savez_compressed(out/'predictions.npz',fit=tr,query=va,parent=parent,v20y=b,residual=r,experts=experts)
    write(out/'DONE.json',dict(status='completed',task=t,seconds=time.monotonic()-start,prediction_sha256=sha(out/'predictions.npz'),parent_sha256=ahash(parent),product_selected_epochs=epochs,residual_seconds=rm.get('runtime_seconds'),scope='actual fresh parent training; no official evaluation'))

def capacity():
    cpu=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (os.cpu_count() or 1)
    try:
        q,p=Path('/sys/fs/cgroup/cpu.max').read_text().split()
        if q!='max':cpu=min(cpu,max(1,int(int(q)/int(p))))
    except (OSError,ValueError):pass
    free=psutil.virtual_memory().available/2**30
    try:
        limit=Path('/sys/fs/cgroup/memory.max').read_text().strip()
        used=int(Path('/sys/fs/cgroup/memory.current').read_text())
        if limit!='max':free=min(free,(int(limit)-used)/2**30)
    except (OSError,ValueError):pass
    # One core reserved on >=4-core machines; memory reserve is 1.2 GiB.
    return max(1,min(cpu-1 if cpu>=4 else cpu,int(max(0,free-1.2)/1.25)))

def run_commands(commands,folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    pending=list(commands);active=[];done=[];peak=0
    while pending or active:
        cap=capacity()
        while pending and len(active)<cap and before_deadline():
            name,cmd=pending.pop(0);stream=(folder/(name+'.log')).open('w',encoding='utf-8')
            p=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT,cwd=REPO)
            active.append((name,p,stream,time.monotonic()));peak=max(peak,len(active))
        for item in list(active):
            name,p,stream,beg=item
            if p.poll() is not None:
                stream.close();done.append(dict(id=name,returncode=p.returncode,seconds=time.monotonic()-beg));active.remove(item)
            elif not before_deadline() or time.monotonic()-beg>2700:
                p.terminate()
        if not before_deadline():
            done.extend(dict(id=n,returncode=None,status='deadline_not_started') for n,_ in pending);pending=[]
        write(folder/'STATE.json',dict(queued=len(pending),active=[a[0] for a in active],completed=done,capacity=cap,peak_parallel=peak))
        if active:time.sleep(1)
    return done

def assemble(fold):
    root=CACHE/fold;manifest=read(root/'MANIFEST.json');s=manifest['identity']['splits'];d,names=data()
    arrays={k:np.asarray(s[k],int) for k in ('train','valid','inner_train','inner_stop')}
    arrays['parent_train']=np.full((len(s['train']),2),np.nan)
    arrays['parent_inner_train']=np.full((len(s['inner_train']),2),np.nan)
    lookup={role:{v:i for i,v in enumerate(s[key])} for role,key in [('full_oof','train'),('inner_oof','inner_train')]}
    covered={k:set() for k in lookup};receipts=[]
    for job in s['jobs']:
        rid=f"{job['role']}_{job['index']}";f=root/'results'/rid;r=read(f/'DONE.json')
        if r['task']['context']!=manifest['key'] or sha(f/'predictions.npz')!=r['prediction_sha256']:raise ValueError('Cache integrity failed')
        a=np.load(f/'predictions.npz',allow_pickle=False)
        if a['fit'].tolist()!=job['fit'] or a['query'].tolist()!=job['query']:raise ValueError('Cache rows mismatch')
        role=job['role'];p=a['parent']
        if role in lookup:
            if set(job['query'])&covered[role]:raise ValueError('Duplicate OOF assignment')
            ix=[lookup[role][v] for v in job['query']]
            arrays['parent_train' if role=='full_oof' else 'parent_inner_train'][ix]=p
            covered[role].update(job['query'])
        else:arrays['parent_valid' if role=='outer' else 'parent_inner_stop']=p
        receipts.append(r)
    for k in ('parent_train','parent_valid','parent_inner_train','parent_inner_stop'):
        if not np.isfinite(arrays[k]).all():raise ValueError('Missing parent values')
    np.savez_compressed(root/'PACK.npz',**arrays)
    write(root/'PACK.json',dict(context=manifest['key'],sha256=sha(root/'PACK.npz'),receipts=receipts,full_oof_coverage=len(covered['full_oof']),inner_oof_coverage=len(covered['inner_oof']),inner_stop_labels_excluded=True,official_t2_exact_reproduction=False))
    return root/'PACK.npz'

def build(fold):
    root,jobs=freeze(fold)
    if (root/'PACK.json').exists():
        meta=read(root/'PACK.json')
        if meta['context']!=read(root/'MANIFEST.json')['key'] or sha(root/'PACK.npz')!=meta['sha256']:raise ValueError('Stale pack')
        return root/'PACK.npz'
    commands=[]
    for p in jobs:
        if not (root/'results'/p.stem/'DONE.json').exists():commands.append((p.stem,[sys.executable,str(HERE/'parents.py'),'worker',str(p)]))
    results=run_commands(commands,root/'logs')
    if any(r['returncode']!=0 for r in results):raise RuntimeError('Parent tasks not all successful')
    return assemble(fold)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['build','worker']);parser.add_argument('target');a=parser.parse_args()
    if a.action=='build':print(build(a.target))
    else:worker(a.target)

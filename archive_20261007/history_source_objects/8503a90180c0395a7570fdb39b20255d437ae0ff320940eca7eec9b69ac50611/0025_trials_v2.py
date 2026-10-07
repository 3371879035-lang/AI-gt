"""V2 trial harness: authenticate feedback inputs and classify virtual modules.

CLI: freeze --spec SPEC; run --run RUN; analyze --run RUN.
SPEC binds proposal_path and selection_path (selected_job_ids), explicit jobs,
output_dir, prior_fit_jobs, max_fits<=42 and a deadline no later than DEADLINE.
Each job supplies id,module_path,source_paths,recipe,seed,fold,deployment,
hypothesis,mechanism_control (same-batch job ID or null). An optional
historical_parent={run_dir,id} authenticates an existing same-context parent.
source_paths must include every local runtime dependency. No model receives
evaluation labels. No transport adapter is silently inserted.

The 42 limit counts structural fit jobs, not every inner estimator.fit call.
The root research agent supplies cumulative prior_fit_jobs across batches;
actual_fit_count from each model is reported separately, never inferred.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
import traceback

for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LEGACY = HERE.parent / 'structural_dream_20260927_r24_relation_control/research.py'
SCHEDULER = HERE.parent / 'structural_dream_20260927/resource_scheduler.py'
DEADLINE = '2026-09-28T01:06:33+08:00'
SCOPES = {'time','iron','both','full_time'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def timestamp(value):
    result = datetime.fromisoformat(value.replace('Z','+00:00'))
    require(result.tzinfo is not None, 'Timezone-aware deadline required')
    return result.timestamp()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_new(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def resolve(path, repo):
    path = Path(path)
    return (path if path.is_absolute() else Path(repo)/path).resolve()


def load(path):
    path=Path(path).resolve()
    name='_v8_dependency_'+fingerprint(str(path))[:16]+'_'+sha(path)[:12]
    if name not in sys.modules:
        spec=importlib.util.spec_from_file_location(name,path)
        module=importlib.util.module_from_spec(spec)
        sys.modules[name]=module
        spec.loader.exec_module(module)
    return sys.modules[name]


def boundary(value):
    require(value.get('official_score') is None and not any(value.get(k,False) for k in
            ('confirmation_used','uses_confirmation','test_labels_used')), 'Non-development evidence rejected')


def checked(path, expected, hashes):
    path=Path(path).resolve();value=sha(path)
    require(expected is None or value==expected,'Frozen artifact changed: '+str(path))
    hashes[str(path)]=value
    return path


def load_baseline(repo, fold):
    """Read and authenticate exact historical development rows and references."""
    import numpy as np
    repo=Path(repo).resolve();require(fold in ('dev0','dev1'),'Development fold required')
    run=repo/'work/structural_dream_20260927_r24_relation_control/runs'/fold
    hashes={};protocol=read(checked(run/'PROTOCOL.json',None,hashes));boundary(protocol)
    batch=read(checked(run/'BATCH.json',None,hashes));boundary(batch)
    for mapping in (protocol['inputs'],batch['source_hashes']):
        for path,digest in mapping.items():checked(resolve(path,repo),digest,hashes)
    detail=protocol['fold'];tr=np.asarray(detail['train'],dtype=int);va=np.asarray(detail['valid'],dtype=int)
    require(detail['fold']==fold and len(tr)>0 and len(va)>0,'Fold identity differs')
    require(len(set(tr))==len(tr) and len(set(va))==len(va) and not set(tr)&set(va),'Duplicate or overlapping rows')
    with np.load(checked(resolve(detail['path'],repo),detail['sha256'],hashes),allow_pickle=False) as arrays:
        require(np.array_equal(arrays['train'],tr) and np.array_equal(arrays['valid'],va),'Historical row order differs')
        mdv2=arrays['pred'].copy()
    with np.load(checked(resolve(detail['source_prediction'],repo),detail['source_sha256'],hashes),allow_pickle=False) as arrays:
        require(np.array_equal(arrays['pred'],mdv2),'Historical source predictions differ')
        if 'train' in arrays:require(np.array_equal(arrays['train'],tr),'Historical source training rows differ')
        if 'valid' in arrays:require(np.array_equal(arrays['valid'],va),'Historical source evaluation rows differ')
    require(protocol['baseline_expert_seeds']==[260927,260928],'Both fixed Product seeds required')
    legacy=load(checked(LEGACY,None,hashes));stack=[]
    jobs={job['id']:job for job in batch['jobs']}
    require(len(jobs)==len(batch['jobs']),'Duplicate historical reference IDs')
    for seed in protocol['baseline_expert_seeds']:
        ident=f'champion_expert_{seed}';job=jobs[ident]
        require(job['seed']==seed and job['kind']=='reference','Historical reference recipe differs')
        result=read(checked(run/'jobs'/ident/'result.json',None,hashes));boundary(result)
        prediction=checked(run/'jobs'/ident/'prediction.npz',result['prediction_sha256'],hashes)
        stack.append(legacy.verify_result(job,result,protocol,prediction))
    strong=mdv2.copy();strong[:,1]=.5*mdv2[:,1]+.5*np.mean(stack,axis=0)[:,1]
    core_path=checked(repo/'work/v20y_final_20260926/core.py',None,hashes)
    core=load(core_path);data=core.read_train(core_path.parent/'data')
    x=data[core.ALL_FEATURES].to_numpy(float);y=data[['tap_iron','tap_time_len']].to_numpy(float)
    require(min(tr.min(),va.min())>=0 and max(tr.max(),va.max())<len(y),'Rows outside training dataset')
    require(np.isfinite(x).all() and np.isfinite(y).all() and (y>0).all(),'Invalid training data')
    metric(y[va],strong)
    return dict(fold=fold,protocol=protocol,train=tr,valid=va,x=x,y=y,feature_names=list(core.ALL_FEATURES),
                mdv2=mdv2,strong=strong,input_sha256=hashes)


def metric(y,pred):
    import numpy as np
    y=np.asarray(y,float);pred=np.asarray(pred,float)
    require(y.shape==pred.shape and y.ndim==2 and y.shape[1]==2,'Expected matching Nx2 predictions')
    require(np.isfinite(pred).all() and (pred>0).all() and np.isfinite(y).all() and (y>0).all(),'Invalid predictions/targets')
    error=np.abs(y-pred).sum(0)/np.abs(y).sum(0)
    return dict(score=float(100-50*error.sum()),wmape_iron=float(error[0]),wmape_time=float(error[1]),n=len(y))


def deploy(raw,strong,mdv2,scope):
    import numpy as np
    raw,strong,mdv2=(np.asarray(x,float) for x in (raw,strong,mdv2))
    require(scope in SCOPES and raw.shape==strong.shape==mdv2.shape and raw.ndim==2 and raw.shape[1]==2,'Invalid deployment')
    result=strong.copy()
    if scope=='both':result=raw.copy()
    elif scope=='time':result[:,1]=.5*mdv2[:,1]+.5*raw[:,1]
    elif scope=='full_time':result[:,1]=raw[:,1]
    else:result[:,0]=raw[:,0]
    require(np.isfinite(result).all() and (result>0).all(),'Invalid deployed predictions')
    return result


def selected_jobs(jobs, selected):
    by_id={job['id']:job for job in jobs}
    require(len(by_id)==len(jobs),'Duplicate job IDs')
    require(isinstance(selected,list) and selected and len(set(selected))==len(selected) and set(selected)<=set(by_id),'Invalid selected job IDs')
    result=[];done=set();active=set()
    def visit(ident):
        require(ident in by_id,'Unknown mechanism control')
        require(ident not in active,'Cyclic mechanism control')
        if ident in done:return
        active.add(ident);job=by_id[ident];parent=job.get('mechanism_control')
        if parent and parent!=ident:
            require(parent in by_id,'Unknown mechanism control')
            require(all(job.get(k)==by_id[parent].get(k) for k in ('fold','seed','deployment')),'Mechanism control context differs')
            visit(parent)
        active.remove(ident);done.add(ident);result.append(job)
    for ident in selected:visit(ident)
    return result


def historical_parent(job, bundle, repo, hashes):
    parent=job.get('historical_parent')
    if not parent:return None
    require(not job.get('mechanism_control'),'Use one explicit local parent source')
    run=resolve(parent['run_dir'],repo);ident=parent['id']
    require(re.fullmatch(r'[A-Za-z0-9_.-]+',ident) is not None,'Invalid parent ID')
    protocol=read(checked(run/'PROTOCOL.json',None,hashes));boundary(protocol)
    require(protocol['evidence_group']==bundle['protocol']['evidence_group'],'Historical parent context differs')
    require(all(protocol['fold'][k]==bundle['protocol']['fold'][k] for k in ('train','valid')),'Historical parent rows differ')
    batch=read(checked(run/'BATCH.json',None,hashes))
    for mapping in (protocol['inputs'],batch['source_hashes']):
        for path,digest in mapping.items():checked(resolve(path,repo),digest,hashes)
    matches=[item for item in batch['jobs'] if item['id']==ident]
    require(len(matches)==1 and matches[0]['seed']==job['seed'],'Historical parent seed/recipe differs')
    result=read(checked(run/'jobs'/ident/'result.json',None,hashes));boundary(result)
    path=checked(run/'jobs'/ident/'prediction.npz',result['prediction_sha256'],hashes)
    raw=load(LEGACY).verify_result(matches[0],result,protocol,path)
    return deploy(raw,bundle['strong'],bundle['mdv2'],job['deployment'])


def freeze(spec_path, *, repo=REPO):
    repo=Path(repo).resolve();spec_path=resolve(spec_path,repo);spec=read(spec_path);boundary(spec)
    out=resolve(spec['output_dir'],repo);require(not out.exists(),'Output already exists')
    deadline=spec.get('deadline',DEADLINE)
    require(time.time()<timestamp(deadline)<=timestamp(DEADLINE),'Trial deadline exceeded or expanded')
    maximum=spec.get('max_fits',42);prior=spec.get('prior_fit_jobs',0)
    require(type(maximum) is int and 0<maximum<=42 and type(prior) is int and prior>=0,'Invalid cumulative fit-job budget')
    proposal_path=resolve(spec['proposal_path'],repo);selection_path=resolve(spec['selection_path'],repo)
    proposal=read(proposal_path);selection=read(selection_path);boundary(proposal);boundary(selection)
    require(proposal,'Empty research proposal')
    selected=selected_jobs(spec['jobs'],selection['selected_job_ids'])
    require(prior+len(selected)<=maximum,'Cumulative fit-job budget exceeded')
    hashes={}
    for path in (spec_path,proposal_path,selection_path,Path(__file__),LEGACY,SCHEDULER):checked(path,None,hashes)
    feedback_inputs=proposal.get('feedback_inputs',{})
    require(isinstance(feedback_inputs,dict),'Proposal feedback_inputs must be a hash mapping')
    for path,digest in feedback_inputs.items():
        require(isinstance(digest,str) and re.fullmatch(r'[0-9a-f]{64}',digest) is not None,'Invalid feedback digest')
        checked(resolve(path,repo),digest,hashes)
    for key in ('policy_output_path','policy_path'):
        if selection.get(key):checked(resolve(selection[key],repo),selection.get(key.replace('_path','_sha256')),hashes)
    bundles={fold:load_baseline(repo,fold) for fold in {job['fold'] for job in spec['jobs']}}
    for bundle in bundles.values():hashes.update(bundle['input_sha256'])
    for job in spec['jobs']:
        boundary(job)
        require(isinstance(job.get('id'),str) and re.fullmatch(r'[A-Za-z0-9_-]+',job['id']) is not None,'Unsafe job ID')
        require(type(job.get('seed')) is int and job.get('hypothesis') and isinstance(job.get('recipe'),dict),'Explicit seed, recipe and hypothesis required')
        require(job.get('deployment') in SCOPES,'Unknown target deployment')
        require(not job.get('transport_adapter'),'Transport adapter must be separately implemented and authenticated')
        module=resolve(job['module_path'],repo);dependencies={resolve(p,repo) for p in job.get('source_paths',[])}
        require(module in dependencies,'Model module must occur in source_paths')
        for path in dependencies:checked(path,None,hashes)
        historical_parent(job,bundles[job['fold']],repo,hashes)
    # No job directory or output is created before all policy/evidence checks.
    for path,digest in hashes.items():require(sha(path)==digest,'Source changed during freeze')
    out.mkdir(parents=True,exist_ok=False);snapshots={}
    for index,(path,digest) in enumerate(sorted(hashes.items())):
        target=out/'snapshots'/f'{index:04d}_{Path(path).name}';target.parent.mkdir(exist_ok=True)
        with target.open('xb') as stream:stream.write(Path(path).read_bytes())
        require(sha(target)==digest,'Source changed while snapshotting')
        snapshots[path]=dict(path=target.relative_to(out).as_posix(),sha256=digest)
    manifest=dict(schema_version=1,created_at=now(),repo=str(repo),spec=spec,spec_sha256=sha(spec_path),
        proposal_sha256=sha(proposal_path),selection_sha256=sha(selection_path),selected_job_ids=[j['id'] for j in selected],
        selected_fit_job_count=len(selected),prior_fit_jobs=prior,max_fit_jobs=maximum,deadline=deadline,
        input_sha256=hashes,snapshots=snapshots,official_score=None,confirmation_used=False,
        fit_count_semantics='One scheduled recipe/fold/seed job; actual inner fits reported separately by model')
    write_new(out/'MANIFEST.json',manifest)
    write_new(out/'BINDING.json',dict(manifest_sha256=sha(out/'MANIFEST.json')))
    verify(out)
    return manifest


def verify(run):
    run=Path(run).resolve();manifest=read(run/'MANIFEST.json')
    require(read(run/'BINDING.json')['manifest_sha256']==sha(run/'MANIFEST.json'),'Manifest changed')
    for path,digest in manifest['input_sha256'].items():require(sha(path)==digest,'Frozen source/input changed: '+path)
    for path,item in manifest['snapshots'].items():
        target=(run/item['path']).resolve();require(target.is_relative_to(run/'snapshots'),'Snapshot escaped run')
        require(sha(target)==item['sha256']==manifest['input_sha256'][path],'Snapshot changed')
    selected=read(resolve(manifest['spec']['selection_path'],manifest['repo']))['selected_job_ids']
    require([j['id'] for j in selected_jobs(manifest['spec']['jobs'],selected)]==manifest['selected_job_ids'],'Policy closure changed')
    return manifest


def sanitize(value):
    import numpy as np
    if isinstance(value,dict):return {k:sanitize(v) for k,v in value.items() if not isinstance(v,np.ndarray)}
    if isinstance(value,(tuple,list)):return [sanitize(v) for v in value]
    if isinstance(value,np.generic):return value.item()
    return value


def runtime_sources(modules, repo, bound_hashes):
    """Authenticate real local Python sources, allowing two exact torch proxies.

    torch.ops/classes are runtime namespace proxies, not source modules. Their
    synthetic relative __file__ values must never hide an actual local file.
    All other real or claimed repository Python sources remain fail-closed.
    """
    repo=Path(repo).resolve();found=[]
    virtual={'torch.ops':'_ops.py','torch.classes':'_classes.py'}
    for name,imported in modules.items():
        source=getattr(imported,'__file__',None)
        if not isinstance(source,str) or not source.endswith('.py'):continue
        target=resolve(source,repo)
        if (name in virtual and source==virtual[name] and getattr(imported,'__spec__',None) is None
                and not Path(source).is_absolute() and not target.exists()):
            continue
        if target.is_relative_to(repo) and target!=Path(__file__).resolve():
            require(str(target) in bound_hashes,'Unfrozen local runtime dependency: '+str(target))
            require(target.is_file() and sha(target)==bound_hashes[str(target)],'Frozen runtime dependency changed: '+str(target))
            found.append(str(target))
    return sorted(set(found))


def worker(run, ident):
    import numpy as np
    from threadpoolctl import threadpool_limits
    run=Path(run).resolve();manifest=verify(run)
    require(ident in manifest['selected_job_ids'],'Job is not selected')
    require(time.time()<timestamp(manifest['deadline']),'Trial deadline exhausted')
    job=next(j for j in manifest['spec']['jobs'] if j['id']==ident)
    folder=run/'jobs'/ident;folder.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();result=dict(id=ident,proposal=job,manifest_sha256=sha(run/'MANIFEST.json'),
        started_at=now(),status='running',official_score=None,confirmation_used=False,fit_job_count=1)
    lock=threading.Lock()
    def expire():
        with lock:
            if not (folder/'result.json').exists():
                failed={**result,'status':'deadline_exceeded','completed_at':now(),'seconds':time.monotonic()-start,'error':'Absolute research deadline reached'}
                write_new(folder/'result.json',failed)
                print(json.dumps(failed),flush=True)
        os._exit(124)
    timer=threading.Timer(max(.001,timestamp(manifest['deadline'])-time.time()),expire);timer.daemon=True;timer.start()
    try:
        bundle=load_baseline(manifest['repo'],job['fold']);tr=bundle['train'];va=bundle['valid']
        model_path=resolve(job['module_path'],manifest['repo']);sys.path.insert(0,str(model_path.parent))
        module=load(model_path)
        with threadpool_limits(limits=1):
            raw,meta=module.fit_predict(job['recipe'],bundle['x'][tr].copy(),bundle['y'][tr].copy(),bundle['x'][va].copy(),
                                        seed=job['seed'],feature_names=list(bundle['feature_names']))
        require(isinstance(meta,dict) and 'train_predictions' in meta,'Fitted training predictions required')
        require(not {'train','valid','raw','deployed'} & set(meta),'Reserved prediction array key in model metadata')
        metadata_arrays={key:value for key,value in meta.items() if isinstance(value,np.ndarray)}
        require(all(isinstance(key,str) and not value.dtype.hasobject for key,value in metadata_arrays.items()),
                'Metadata arrays require string names and non-object dtypes')
        if 'base_eval_predictions' in meta:
            base_eval=np.asarray(meta['base_eval_predictions'],float)
            require(base_eval.shape==bundle['strong'].shape and np.isfinite(base_eval).all(),
                    'Reconstructed baseline shape or values differ')
            result['baseline_match_max_abs']=float(np.max(np.abs(base_eval-bundle['strong'])))
            require(np.allclose(base_eval,bundle['strong'],rtol=0.,atol=1e-8),
                    'Reconstructed baseline differs from authenticated strong reference')
            metadata_arrays['base_eval_predictions']=base_eval
        raw=np.asarray(raw,float);train_pred=np.asarray(meta['train_predictions'],float)
        raw_metrics=metric(bundle['y'][va],raw);train_metrics=metric(bundle['y'][tr],train_pred)
        deployed=deploy(raw,bundle['strong'],bundle['mdv2'],job['deployment'])
        actual=meta.get('actual_fit_count')
        require(actual is None or (type(actual) is int and actual>=0),'Invalid actual inner fit count')
        # Catch omitted local runtime Python dependencies, including dynamic imports.
        local_modules=runtime_sources(dict(sys.modules),manifest['repo'],manifest['input_sha256'])
        verify(run)
        with (folder/'prediction.npz').open('xb') as stream:
            arrays={**metadata_arrays,'train_predictions':train_pred,'train':tr,'valid':va,'raw':raw,'deployed':deployed}
            np.savez_compressed(stream,**arrays)
        result.update(status='completed',raw_metrics=raw_metrics,training_metrics=train_metrics,
            deployed_metrics=metric(bundle['y'][va],deployed),learner=sanitize(meta),actual_fit_count=actual,
            actual_fit_count_is_lower_bound=bool(meta.get('actual_fit_count_is_lower_bound',False)),
            prediction_sha256=sha(folder/'prediction.npz'),evidence_group=bundle['protocol']['evidence_group'],runtime_source_paths=sorted(set(local_modules)))
    except Exception:
        result.update(status='failed',error=traceback.format_exc())
    finally:
        timer.cancel()
    result.update(completed_at=now(),seconds=time.monotonic()-start)
    with lock:write_new(folder/'result.json',result)
    return result


def run_batch(run):
    run=Path(run).resolve();manifest=verify(run)
    require(time.time()<timestamp(manifest['deadline']),'Trial deadline exhausted')
    by_id={j['id']:j for j in manifest['spec']['jobs']};jobs=[]
    for ident in manifest['selected_job_ids']:
        job=by_id[ident]
        jobs.append(dict(id=ident,command=[sys.executable,'-X','utf8','-B',str(Path(__file__).resolve()),'worker','--run',str(run),'--id',ident],
            cwd=manifest['repo'],threads=1,estimate_gib=float(job.get('estimate_gib',1.1)),resource_group=job.get('resource_group',Path(job['module_path']).stem),
            timeout_seconds=min(float(job.get('timeout_seconds',2700)),max(1.,timestamp(manifest['deadline'])-time.time()))))
    result=load(SCHEDULER).execute_jobs(jobs,run/'execution',deadline=manifest['deadline'])
    verify(run)
    return result


def analyze(run):
    import numpy as np
    run=Path(run).resolve();manifest=verify(run);jobs={j['id']:j for j in manifest['spec']['jobs']}
    bundles={fold:load_baseline(manifest['repo'],fold) for fold in {jobs[i]['fold'] for i in manifest['selected_job_ids']}}
    results={};predictions={};rows=[];executions={}
    for ident in manifest['selected_job_ids']:
        execution=run/'execution/jobs'/ident/'RESULT.json'
        if execution.exists():
            value=read(execution);require(value['id']==ident,'Scheduler result ID differs')
            executions[ident]=value
        path=run/'jobs'/ident/'result.json'
        if not path.exists():continue
        result=read(path);boundary(result)
        require(result['proposal']==jobs[ident] and result['id']==ident and result['manifest_sha256']==sha(run/'MANIFEST.json'),'Result binding changed')
        results[ident]=result
        if result['status']!='completed':continue
        path=path.with_name('prediction.npz');require(sha(path)==result['prediction_sha256'],'Saved prediction changed')
        bundle=bundles[jobs[ident]['fold']]
        with np.load(path,allow_pickle=False) as arrays:
            require(np.array_equal(arrays['train'],bundle['train']) and np.array_equal(arrays['valid'],bundle['valid']),'Saved prediction rows differ')
            expected=deploy(arrays['raw'],bundle['strong'],bundle['mdv2'],jobs[ident]['deployment'])
            require(np.array_equal(expected,arrays['deployed']),'Saved deployment changed')
            require(metric(bundle['y'][bundle['valid']],expected)==result['deployed_metrics'],'Saved metric changed')
            require(metric(bundle['y'][bundle['valid']],arrays['raw'])==result['raw_metrics'],'Saved raw metric changed')
            require(metric(bundle['y'][bundle['train']],arrays['train_predictions'])==result['training_metrics'],'Saved training metric changed')
            predictions[ident]=expected
    for ident in manifest['selected_job_ids']:
        job=jobs[ident];result=results.get(ident);bundle=bundles[job['fold']]
        execution=executions.get(ident,{})
        status=result['status'] if result else execution.get('status','unobserved')
        if not result and status=='completed':status='missing_model_result'
        row=dict(id=ident,fold=job['fold'],seed=job['seed'],status=status,hypothesis=job['hypothesis'],deployment=job['deployment'],mechanism_control=job.get('mechanism_control'))
        if execution:row['execution']=execution
        if result:row.update(seconds=result['seconds'],result_sha256=sha(run/'jobs'/ident/'result.json'),actual_fit_count=result.get('actual_fit_count'),
                            actual_fit_count_is_lower_bound=result.get('actual_fit_count_is_lower_bound',False))
        if ident in predictions:
            metrics=result['deployed_metrics'];strong=metric(bundle['y'][bundle['valid']],bundle['strong'])
            parent_id=job.get('mechanism_control');parent=predictions.get(parent_id)
            if job.get('historical_parent'):parent=historical_parent(job,bundle,manifest['repo'],{})
            parent_metrics=metric(bundle['y'][bundle['valid']],parent) if parent is not None else None
            targets=('iron','time') if job['deployment']=='both' else ('iron',) if job['deployment']=='iron' else ('time',)
            evaluation=sum(result['raw_metrics']['wmape_'+k] for k in targets)/len(targets)
            training=sum(result['training_metrics']['wmape_'+k] for k in targets)/len(targets)
            row.update(metrics=metrics,strong_metrics=strong,delta_strong=metrics['score']-strong['score'],parent_metrics=parent_metrics,
                delta_parent=metrics['score']-parent_metrics['score'] if parent_metrics else None,
                raw_metrics=result['raw_metrics'],training_metrics=result['training_metrics'],gap=50*(evaluation-training),
                gap_basis='raw active target fitted versus evaluation WMAPE')
        rows.append(row)
    verify(run)
    started=set(results)|{ident for ident,value in executions.items() if value.get('started_at') is not None}
    unknown=sorted(i for i in started if results.get(i,{}).get('actual_fit_count') is None)
    lower_bound=sorted(i for i,r in results.items() if r.get('actual_fit_count') is not None and
                       r.get('actual_fit_count_is_lower_bound',r.get('learner',{}).get('actual_fit_count_is_lower_bound',False)))
    return dict(created_at=now(),manifest_sha256=sha(run/'MANIFEST.json'),rows=rows,fit_jobs_started=len(started),
        actual_inner_fits=sum(r['actual_fit_count'] for r in results.values() if r.get('actual_fit_count') is not None),
        actual_inner_fit_count_unknown=unknown,actual_inner_fit_count_lower_bound_jobs=lower_bound,
        actual_inner_fit_count_is_exact=bool(started) and not unknown and not lower_bound,
        actual_inner_fit_count_semantics='Sum of model-reported counts; a lower bound if any model declares one or any started job lacks a count. Composite calls do not enumerate internal estimator fits.',
        official_score=None,confirmation_used=False,limitation='Historically reused development; fitted raw training gap is not final mixture OOF generalization evidence')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('freeze','run','analyze','worker'))
    parser.add_argument('--spec',type=Path);parser.add_argument('--run',type=Path);parser.add_argument('--id')
    args=parser.parse_args()
    if args.action=='freeze':value=freeze(args.spec)
    elif args.action=='run':value=run_batch(args.run)
    elif args.action=='worker':
        value=worker(args.run,args.id);print(json.dumps(value,ensure_ascii=False));return 0 if value['status']=='completed' else 1
    else:
        value=analyze(args.run);write_new(args.run/'FEEDBACK.json',value)
    print(json.dumps(value,ensure_ascii=False,indent=2));return 0


if __name__=='__main__':
    raise SystemExit(main())

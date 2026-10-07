"""Warm supervised-adaptation entry; query features are physically absent.

Scientific execution is fail-closed without a new reviewed source freeze and
live admission. Engineering requests never satisfy a scientific receipt.
This source is in integration, and does not itself authorize any launch.
"""
from __future__ import annotations
import argparse,copy,hashlib,importlib,inspect,json,os,platform,sys,time
from pathlib import Path

SOURCE_FILES=('feature_model.py','adaptation_engine.py','packet_contract.py','research_worker.py','saved_audit.py','control_schema.py')
ARMS={'marginal_tether':'marginal_ssl_frozen','marginal_plain':'marginal_ssl_frozen',
      'identity_tether':'identity_ssl_frozen','identity_plain':'identity_ssl_frozen'}
POINTS=[0,500,2000,6000]
OLD_CLOSURE_SHA='59ac6481648c86c1bc231e7ac2125d3b532bfc2b891fcf5be15f53073cdb3ca2'
OLD_FREEZE_SHA='676684084b421be144cbab91e3daa8e637bf794f26e86ca850dcc8e360c17eab'
PROPOSAL_SHA='3927c8b94ad26a80c06514f209b9a5c107e7e4755a1ecb19ade636edc71e5699'

def require(ok,message):
    if not ok:raise ValueError(message)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def read(p,expected):
    p=Path(p);require(p.is_absolute() and p.is_file() and not p.is_symlink() and sha(p)==expected,'Physical metadata/hash binding '+str(p))
    return json.loads(p.read_text('utf-8-sig'))
def write_new(p,value):
    p=Path(p);require(not p.exists(),'Preserve earlier outputs');p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf8',newline='\n') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    return {'path':str(p),'sha256':sha(p)}
def reference(p,complete=None):
    r={'path':str(p),'sha256':sha(p)}
    if complete is not None:r['complete_state_sha256']=complete
    return r
def own_identity():
    import psutil
    p=psutil.Process(os.getpid())
    argv=p.cmdline()
    return {'pid':p.pid,'create_time':p.create_time(),'executable':p.exe(),'argv':argv,'argv_sha256':digest(argv)}

def context(intent_path,intent_sha,freeze_path=None,freeze_sha=None,engineering=False,entry='research_worker.py',audit=False):
    i=read(intent_path,intent_sha)
    if engineering:
        require(i['schema']=='warm_adaptation_engineering_request_v1' and i['research_updates_admitted']==0,'Explicit bounded engineering request')
        require(i['mode'] in ('cpu_zero_update','cuda_engineering') and i['target_step']<=16,'Bounded engineering mode')
        require(i['target_step']>=0 and (i['mode']!='cpu_zero_update' or i['target_step']==0),'CPU actual FIT mode is zero update')
        f=None;binding=i['study_binding'];capref=i['audit_capsule'] if audit else i['stage_capsule']
        approval=read(i['engineering_authority']['path'],i['engineering_authority']['sha256'])
        require(approval['passed'] and approval['source_hashes']==i['source_hashes'] and approval['mode']==i['mode'], 'Actual engineering source authority')
        require(i['target_step']<=approval['max_updates'] and approval['research_updates']==0,'Bounded update authority')
    else:
        f=read(freeze_path,freeze_sha)
        require(f['schema']=='warm_adaptation_source_freeze_v1' and f['status']=='valid' and f['simulation_only'] is False,'New scientific freeze required')
        require('freeze_sha256' not in f['study_binding'],'Freeze may not contain its own byte hash')
        binding=dict(f['study_binding'],freeze_sha256=freeze_sha)
        require(i['schema']=='warm_adaptation_launch_intent_v1' and i['simulation_only'] is False and i['study_binding']==binding,'Scientific intent source/freeze')
        require(i['start_step']==0 and i['target_step']==6000 and i['checkpoint_points']==POINTS,'Only fixed new adaptation6000 admitted')
        require(binding['old_root_closure_sha256']==OLD_CLOSURE_SHA and binding['old_source_freeze_sha256']==OLD_FREEZE_SHA,'Closed actual ancestry')
        closure=read(f['old_scientific_closure']['path'],f['old_scientific_closure']['sha256']);require(f['old_scientific_closure']['sha256']==OLD_CLOSURE_SHA,'Original closed authority bytes')
        review=read(f['root_source_review']['path'],f['root_source_review']['sha256'])
        require(review['passed'] and review['source_hashes']==f['source_hashes'] and review['study_binding']==f['study_binding'],'New root reviewed source graph')
        require('root_live_admission' not in f and 'engine_admissions' not in f,'Freeze cannot depend on its later live admission')
        live=read(i['root_live_admission']['path'],i['root_live_admission']['sha256'])
        require(live['schema']=='supervised_adaptation_root_admission_v1' and live['status']=='ADMITTED'
            and live['kind']=='scientific_adaptation' and live['target_updates']==6000
            and live['live_launch_authorized'] is True and live['study_binding']==binding,'New live scientific authority')
        require(all(live[k] is True for k in ('parent_transition_passed','CPU_engineering_passed','CUDA_engineering_passed','fresh_saved_decoder_passed','source_packet_environment_passed')),'Necessary engineering gates')
        require(i['scope_binding']==f['scopes'][i['scope']] and i['seed']==f['seeds'][i['scope']],'Frozen exact FIT scope and seed')
        parent_name=i['scope']+'__'+ARMS[i['arm']]
        require(i['parent_binding']==f['parent_bindings'][parent_name],'Actual terminal parent binding')
        require(i['initial_state_binding']==f['initial_state_bindings'][parent_name],'Reviewed zero-step optimizer/reference transition')
        require(i['stage_capsule']==f['stage_capsules'][parent_name] and i['audit_capsule']==f['audit_capsules'][parent_name],'Frozen physical capsule descriptors')
        require(i['environment_contract']==f['environment_contract'],'Frozen runtime environment')
        capref=i['audit_capsule'] if audit else i['stage_capsule']
    require(binding['proposal_sha256']==PROPOSAL_SHA,'Fixed selected proposal')
    require(i['arm'] in ARMS and i['stage']=='supervised_adaptation' and i['chain_id']==i['scope']+'__'+i['arm'],'Exact chain/stage')
    require(i['scope'] in ('repeat_f0_inner','repeat_f1_inner','repeat_f2_inner') and i['threads']==2,'Exact actual FIT scope/thread contract')
    require(i['parent_binding']['inherited_SSL_steps']==6000 and i['parent_binding']['inherited_head_steps']==6000,'Warm ancestry distinct from new clock')
    cap=Path(capref['path']);require(cap.is_absolute() and cap.is_dir() and not cap.is_symlink(),'Absolute physical capsule')
    require(not any(x.is_symlink() for x in cap.rglob('*')),'No capsule symlinks')
    m=read(cap/'CAPSULE.json',capref['manifest_sha256'])
    require(m['schema']=='warm_adaptation_capsule_v1' and m['kind']==('audit' if audit else 'training') and m['scope']==i['scope'],'Physical stage capsule scope')
    sources=m['source_hashes'];require(set(sources)==set(SOURCE_FILES) and digest(sources)==binding['source_bundle_sha256'],'Exact6 source graph')
    if not engineering:require(sources==f['source_hashes'],'Frozen source graph')
    else:require(sources==i['source_hashes'],'Engineering reviewed source graph')
    for name,expected in sources.items():require(sha(cap/name)==expected,'Physical source changed '+name)
    inputs={'features.pt','targets.pt','PARENT.pt','PARENT_RESULT.json','PARENT_AUDIT.json'}
    if audit:inputs.update({'query.pt','PARENT_QUERY_PREDICTION.npz'})
    require(set(m['files'])==inputs,'Physical input split')
    require({x.relative_to(cap).as_posix() for x in cap.rglob('*') if x.is_file()}==set(SOURCE_FILES)|inputs|{'CAPSULE.json'},'No extra inputs/query truth/sidecar inside capsule')
    for name,expected in m['files'].items():require(sha(cap/name)==expected,'Physical input changed '+name)
    require(m['files']['features.pt']==i['scope_binding']['FIT_features_sha256'] and m['files']['targets.pt']==i['scope_binding']['FIT_targets_sha256'],'Exact FIT packet bytes')
    require(m['files']['PARENT.pt']==i['parent_binding']['checkpoint']['sha256'] and m['files']['PARENT_RESULT.json']==i['parent_binding']['result']['sha256'] and m['files']['PARENT_AUDIT.json']==i['parent_binding']['saved_audit']['sha256'],'Actual parent source/receipt/checkpoint bytes')
    if audit:require(m['files']['query.pt']==i['scope_binding']['query_features_sha256'],'Query features only decoder scope')
    require(Path(__file__).resolve()==cap/'research_worker.py' and Path(sys.argv[0]).resolve()==cap/entry,'Execute physical hash-bound capsule code')
    environment=read(i['environment_contract']['path'],i['environment_contract']['sha256'])
    require(i['environment_contract']['sha256']==binding['environment_sha256'],'Bound environment bytes')
    return dict(intent=i,intent_sha256=digest(i),intent_file_sha256=intent_sha,binding=binding,freeze=f,cap=cap,manifest=m,
        environment=environment,engineering=engineering,audit=audit,device=('cpu' if engineering and i['mode']=='cpu_zero_update' else 'cuda:0'))

def runtime(ctx):
    require(sys.flags.utf8_mode and sys.flags.dont_write_bytecode,'Python -X utf8 -B required')
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='2'
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');require(os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8','Deterministic CUDA workspace')
    sys.path.insert(0,str(ctx['cap']))
    import torch,numpy as np
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    observed=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,torch_cuda_runtime=torch.version.cuda,
        platform=sys.platform,threads=2,interop_threads=1,deterministic_algorithms=True)
    require(ctx['environment']['runtime']==observed,'Exact Python/Torch/NumPy/CUDA/thread environment')
    modules={name:importlib.import_module(name) for name in ('feature_model','adaptation_engine','packet_contract','control_schema')}
    for name,module in modules.items():require(Path(module.__file__).resolve()==ctx['cap']/(name+'.py'),'No stale imported source '+name)
    require(modules['adaptation_engine'].source_bundle_hash()==ctx['binding']['model_bundle_sha256'],'Mathematical2 source graph distinct from six-source worker bundle')
    if not ctx['engineering']:modules['control_schema'].validate_intent(ctx['intent'])
    require(not torch.cuda.is_initialized(),'No CUDA initialization before actual file-hash admission')
    if ctx['device']=='cuda:0':
        kind='cuda_engineering' if ctx['engineering'] else 'scientific_adaptation'
        # The unchanged core guard reads metadata/hashes only. Imports do not
        # initialize CUDA; missing or changed gates must fail before any probe.
        modules['adaptation_engine'].validate_admission(ctx['intent']['engine_admission'],kind,ctx['intent']['arm'],
            'cuda:0',metadata_binding(ctx),ctx['intent']['target_step'] if ctx['engineering'] else 0)
        require(torch.cuda.is_available() and torch.cuda.device_count()==1,'One dedicated CUDA device and no CPU fallback');torch.cuda.set_device(0)
    ctx.update(torch=torch,np=np,modules=modules,identity=own_identity());return ctx

def data(ctx):
    loader=ctx['modules']['packet_contract'];m=ctx['manifest'];p=ctx['cap'];i=ctx['intent']
    packets={kind:loader.load(p/name,m['files'][name],kind) for kind,name in [('features','features.pt'),('targets','targets.pt')]}
    require(packets['features']['fit_ids']==packets['targets']['fit_ids'] and packets['features']['ordered_ids_sha256']==i['scope_binding']['ordered_FIT_ids_sha256'],'Exact ordered FIT1468 for both tensors')
    require(packets['features']['scope']==packets['targets']['scope']==i['scope'],'FIT scope')
    if ctx['audit']:
        packets['query']=loader.load(p/'query.pt',m['files']['query.pt'],'query')
        require(packets['query']['ordered_ids_sha256']==i['scope_binding']['ordered_query_ids_sha256'],'Query exact order')
    parent_result=read(p/'PARENT_RESULT.json',m['files']['PARENT_RESULT.json']);parent_audit=read(p/'PARENT_AUDIT.json',m['files']['PARENT_AUDIT.json'])
    pb=i['parent_binding'];require(parent_result['status']=='completed' and parent_result['stage_completed_steps']==6000 and parent_result['arm']==ARMS[i['arm']] and parent_result['scope']==i['scope'],'Actual terminal6000 parent only')
    require(parent_result['terminal_checkpoint']['sha256']==pb['checkpoint']['sha256'] and parent_result['terminal_checkpoint']['complete_state_sha256']==pb['complete_state_sha256'],'Original parent terminal state hash')
    require(parent_audit['passed'] and parent_audit['optimizer_updates']==0 and parent_audit['worker_receipt_sha256']==pb['result']['sha256'] and parent_audit['terminal_checkpoint_sha256']==pb['checkpoint']['sha256'] and parent_audit['complete_state_sha256']==pb['complete_state_sha256'],'Actual original fresh saved audit')
    require(all(parent_audit[k] is True for k in ('source_and_freeze_exact','ordered_IDs_exact','all_artifact_hashes_exact',
        'freshprocess_disk_saved_decode_checked','complete_optimizer_RNG_stats_checked','query_truth_physically_absent','frozen_SSL_boundary_exact')),'Original complete parent decoder/source/RNG proof')
    require(parent_result['study_binding']['freeze_sha256']==OLD_FREEZE_SHA and parent_result['study_binding']==pb['original_study_binding'] and parent_result['scope_binding']==pb['original_scope_binding'] and parent_result['source_hashes']==pb['source_hashes'],'Original ancestry source/scope freeze')
    if ctx['audit']:
        require(m['files']['PARENT_QUERY_PREDICTION.npz']==parent_result['prediction']['sha256'],'Original terminal query prediction bytes; never a training input')
    parent=ctx['torch'].load(p/'PARENT.pt',map_location='cpu',weights_only=False)
    require(ctx['modules']['adaptation_engine'].tree_hash(parent)==pb['complete_state_sha256'],'Full parent optimizer/RNG/runtime/ledger state')
    ctx.update(packets=packets,parent=parent,parent_result=parent_result)
    return ctx

def metadata_binding(ctx):
    i=ctx['intent'];pb=i['parent_binding']
    return dict(proposal_sha256=PROPOSAL_SHA,source_sha256=ctx['binding']['model_bundle_sha256'],scope=i['scope'],
        FIT_features_sha256=i['scope_binding']['FIT_features_sha256'],FIT_targets_sha256=i['scope_binding']['FIT_targets_sha256'],
        ordered_FIT_ids_sha256=i['scope_binding']['ordered_FIT_ids_sha256'],parent_checkpoint_sha256=pb['checkpoint']['sha256'],
        parent_complete_state_sha256=pb['complete_state_sha256'],original_study_binding=pb['original_study_binding'],
        original_scope_binding=pb['original_scope_binding'],parent_source_hashes=pb['source_hashes'])
def construct(ctx,saved=None):
    e=ctx['modules']['adaptation_engine'];i=ctx['intent'];p=ctx['packets'];binding=metadata_binding(ctx)
    mode='scientific_adaptation' if not ctx['engineering'] else ('actual_FIT_zero_update' if i['mode']=='cpu_zero_update' else 'cuda_engineering')
    kwargs=dict(engineering_kind=mode,engineering_update_limit=(i['target_step'] if ctx['engineering'] else 0))
    if mode in ('cuda_engineering','scientific_adaptation'):
        kwargs['admission']=i['engine_admission']
    signature=inspect.signature(e.AdaptationSession)
    if 'device' in signature.parameters:kwargs['device']=ctx['device']
    else:require(ctx['device']=='cpu','Model CUDA session implementation unavailable; fail closed')
    session=e.AdaptationSession(ctx['parent'],p['features']['raw_fit_x22'],p['targets']['fit_y_physical'],
        p['features']['fit_ids'],binding,i['arm'],**kwargs)
    initial=dict(initial_model_sha256=e.tree_hash({'representation':session.rep.state_dict(),'head':session.head.state_dict()}),
        head_moments_sha256=session.parent_provenance['head_optimizer_sha256'],row_rng_sha256=e.tensor_hash(session.row_rng.get_state()),
        reference_cache_sha256=e.tensor_hash(session.reference_cache),v0_sha256=e.tensor_hash(session.v0),
        transformed_optimizer_sha256=e.tree_hash(session.opt.state_dict()))
    require(initial==i['initial_state_binding'],'New stage0 function/optimizer/reference/RNG transition admission')
    ctx['initial_state_binding']=initial
    if saved is not None:
        require(saved['schema']=='warm_adaptation_worker_complete_state_v1' and saved['intent']==i and saved['study_binding']==ctx['binding'] and saved['source_hashes']==ctx['manifest']['source_hashes'],'Saved same-source/stage/chain identity')
        session.restore(saved['session']);require(e.tree_hash(session.snapshot())==e.tree_hash(saved['session']),'Exact model/head/ref/cache/alloptimizers/allRNG restore')
    return session

def envelope(ctx,session,trace):
    return dict(schema='warm_adaptation_worker_complete_state_v1',study_binding=ctx['binding'],scope_binding=ctx['intent']['scope_binding'],
        intent=ctx['intent'],source_hashes=ctx['manifest']['source_hashes'],session=session.snapshot(),trace=copy.deepcopy(trace),
        ledger=dict(new_stage_updates=session.step,new_stage_backward_calls=session.backward_calls,ancestry_SSL_steps=6000,ancestry_head_steps=6000))

def decode_FIT(ctx,session):
    e=ctx['modules']['adaptation_engine'];np=ctx['np'];torch=ctx['torch'];before=e.tree_hash(session.snapshot())
    with torch.no_grad():pred=torch.cat([session.predict(x[None,:]) for x in session.fit_x]).detach().cpu().numpy()
    y=session.fit_y.detach().cpu().numpy();wmape=np.abs(pred-y).sum(0)/np.abs(y).sum(0)
    with torch.no_grad():
        h=session.rep.encode(session.fit_x).double();drift=e.functional_tether(h,session.reference_cache,session.v0)
    stats=dict(FIT_only_WMAPE=wmape.tolist(),FIT_only_joint_score=float(100-50*wmape.sum()),FIT_reference_normalized_drift=float(drift),
        head_parameter_norm=float(sum(p.detach().double().square().sum() for p in session.head.parameters()).sqrt()))
    require(e.tree_hash(session.snapshot())==before,'FIT evaluation changed complete training state/RNG')
    require(np.isfinite(pred).all() and (pred>0).all() and np.isfinite(wmape).all(),'Finite physical FIT decode')
    return dict(fit_ids=np.asarray(session.fit_ids),FIT_prediction=pred),stats

def save_point(ctx,session,trace,out):
    e=ctx['modules']['adaptation_engine'];torch=ctx['torch'];np=ctx['np'];prefix=out/('step_%06d'%session.step)
    value=envelope(ctx,session,trace);complete=e.tree_hash(value);checkpoint=prefix.with_suffix('.pt');require(not checkpoint.exists(),'No saved state overwrite');torch.save(value,checkpoint)
    decoded,stats=decode_FIT(ctx,session);dp=out/(prefix.name+'_FIT_decode.npz');np.savez(dp,**decoded)
    sp=out/(prefix.name+'_FIT_statistics.json');write_new(sp,stats)
    require(e.tree_hash(envelope(ctx,session,trace))==complete,'Saving/decode changed complete state')
    return dict(step=session.step,checkpoint=reference(checkpoint,complete),FIT_decode=reference(dp),statistics=reference(sp))

def run(ctx):
    i=ctx['intent'];out=Path(i['output_dir']);require(out.is_absolute() and not out.exists() and not out.resolve().is_relative_to(ctx['cap'].resolve()),'New private output outside input capsule')
    if ctx['freeze'] is not None:require(out.resolve().is_relative_to(Path(ctx['freeze']['runtime_output_root']).resolve()),'Private output root')
    out.mkdir(parents=True,exist_ok=False);write_new(out/'IDENTITY.json',dict(identity=ctx['identity'],intent_file_sha256=ctx['intent_file_sha256'],intent_sha256=ctx['intent_sha256'],source_hashes=ctx['manifest']['source_hashes']))
    start=time.perf_counter();trace=[];records=[];ctx['_updates_completed']=0;ctx['_update_attempt_started']=False
    session=construct(ctx)
    points=i['checkpoint_points'];require(points==sorted(set(points)) and points[0]==0 and points[-1]==i['target_step'],'Fixed savepoint interval')
    records.append(save_point(ctx,session,trace,out))
    while session.step<i['target_step']:
        ctx['_update_attempt_started']=True
        sample=session.update();sample={k:(v if not hasattr(v,'detach') else v.detach().cpu().tolist()) for k,v in sample.items()}
        ctx['_updates_completed']=session.step;ctx['_update_attempt_started']=False
        trace.append(sample)
        if session.step in points:records.append(save_point(ctx,session,trace,out))
    scalar=write_new(out/'SCALAR_TRACE.json',dict(schema='warm_adaptation_scalar_trace_v1',chain_id=i['chain_id'],study_binding=ctx['binding'],samples=trace))
    receipt=dict(schema='warm_adaptation_worker_receipt_v1',status='completed',simulation_only=False,engineering_only=ctx['engineering'],
        intent_sha256=ctx['intent_sha256'],chain_id=i['chain_id'],scope=i['scope'],arm=i['arm'],stage=i['stage'],seed=i['seed'],
        study_binding=ctx['binding'],scope_binding=i['scope_binding'],parent_binding=i['parent_binding'],initial_state_binding=ctx['initial_state_binding'],
        start_step=0,stage_completed_steps=session.step,segment_updates=session.step,optimizer_steps=session.step,backward_calls=session.backward_calls,
        terminal_checkpoint=records[-1]['checkpoint'],checkpoint_records=records,prediction=None,score=None,scalar_trace=scalar,
        source_hashes=ctx['manifest']['source_hashes'],query_features_physically_absent=True,query_truth_physically_absent=True,
        query_metrics_computed=False,inherited_SSL_steps=6000,inherited_head_steps=6000,ancestry_completed_steps=12000+session.step,elapsed_seconds=time.perf_counter()-start,
        identity=ctx['identity'],automatic_retry=False)
    if not ctx['engineering']:ctx['modules']['control_schema'].validate_worker_receipt(i,receipt)
    write_new(out/'RESULT.json',receipt);return receipt

def main():
    p=argparse.ArgumentParser();p.add_argument('--intent-json');p.add_argument('--intent-sha256');p.add_argument('--freeze');p.add_argument('--freeze-sha256')
    p.add_argument('--engineering-request');p.add_argument('--engineering-request-sha256');a=p.parse_args()
    eng=a.engineering_request is not None
    require(eng==(a.engineering_request_sha256 is not None),'Engineering request paired hash')
    require(eng or all((a.intent_json,a.intent_sha256,a.freeze,a.freeze_sha256)),'Scientific intent/freeze bindings required')
    ctx=context(a.engineering_request if eng else a.intent_json,a.engineering_request_sha256 if eng else a.intent_sha256,a.freeze,a.freeze_sha256,engineering=eng)
    ctx=data(runtime(ctx))
    try:run(ctx)
    except BaseException as error:
        out=Path(ctx['intent']['output_dir'])
        if out.is_dir() and not (out/'FAILED.json').exists():
            write_new(out/'FAILED.json',dict(schema='warm_adaptation_worker_failure_v1',error_type=type(error).__name__,error=str(error),
                completed_updates_before_failure=ctx.get('_updates_completed',0),failed_update_may_have_partially_executed=ctx.get('_update_attempt_started',False),
                optimizer_update_total_unknown=ctx.get('_update_attempt_started',False),intent_sha256=ctx['intent_sha256'],identity=ctx['identity'],
                model_quality_result=None,automatic_retry=False,engineering_only=eng))
        raise

if __name__=='__main__':main()

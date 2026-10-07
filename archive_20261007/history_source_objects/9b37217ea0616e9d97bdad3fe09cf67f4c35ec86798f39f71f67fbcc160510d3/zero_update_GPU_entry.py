"""One Root-authorized GPU stage0 entry and another fresh zero-update audit.

Imports the physical six-source worker without changing it. A new Root helper
authorization binds this file and request. Constructor capacity2 is unused;
all optimizer/backward calls are forbidden and every actual clock stays0.
This helper has no scientific receipt/gate writer, SSH, retries or truth input.
"""
import argparse,hashlib,importlib.util,json,os,sys,time
from pathlib import Path

PROPOSAL='3927c8b94ad26a80c06514f209b9a5c107e7e4755a1ecb19ade636edc71e5699'
CORE='ef07ad263b0fbaaf474c10d0fb5f0b6e14140e7c21e3d799a0f5ceed116afda4'
CODE={'feature_model.py','adaptation_engine.py','packet_contract.py','research_worker.py','saved_audit.py','control_schema.py'}
def require(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def read(p,h):
    p=Path(p);require(p.is_absolute() and p.is_file() and not p.is_symlink() and sha(p)==h,'Physical helper input hash '+str(p))
    return json.loads(p.read_text('utf-8-sig'))
def put(p,v):
    require(not p.exists(),'Preserve previous helper output');p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    return {'path':str(p),'sha256':sha(p)}
def guard(a):
    require(sys.flags.utf8_mode and sys.flags.dont_write_bytecode,'Python -X utf8 -B')
    r=read(a.request,a.request_sha256);auth=read(a.authorization,a.authorization_sha256)
    require(set(r)=={'schema','engineering_request','main_output_directory','fresh_output_directory'}
        and r['schema']=='warm_zero_GPU_entry_request_v1','Closed zero-update request')
    i=r['engineering_request']
    require(auth.get('schema')=='warm_zero_update_GPU_entry_authorization_v1' and auth.get('status')=='ADMITTED'
        and auth.get('request_sha256')==a.request_sha256 and auth.get('helper_sha256')==sha(__file__),'Actual Root source/request authorization')
    require(auth.get('proposal_sha256')==PROPOSAL and auth.get('core_source_sha256')==CORE
        and auth.get('source_hashes')==i['source_hashes'] and auth.get('worker_source_bundle_sha256')==digest(i['source_hashes']), 'Current mathematical and six-source graph')
    require(auth.get('permitted_modes')==['main','fresh'] and a.phase in auth['permitted_modes']
        and all(auth.get(k)==0 for k in ('optimizer_updates','backward_calls','scientific_updates')),'Zero actual operation budget')
    require(i['schema']=='warm_adaptation_engineering_request_v1' and i['mode']=='cuda_engineering'
        and i['target_step']==2 and i['research_updates_admitted']==0 and i['checkpoint_points']==[0,2]
        and i['scope']=='repeat_f0_inner' and i['arm']=='marginal_tether' and i['threads']==2
        and i['stage']=='supervised_adaptation' and i['chain_id']=='repeat_f0_inner__marginal_tether','One representative parent, constructor capacity2 only')
    require(auth.get('scope')==i['scope'] and auth.get('arm')==i['arm'],'Root binds representative chain')
    require(set(i['source_hashes'])==CODE and i['study_binding']['source_bundle_sha256']==digest(i['source_hashes'])
        and i['study_binding']['model_bundle_sha256']==CORE and i['study_binding']['proposal_sha256']==PROPOSAL,'Six sources and immutable proposal')
    root=Path(auth['output_directory']);main=Path(r['main_output_directory']);fresh=Path(r['fresh_output_directory'])
    require(root.is_absolute() and main.is_absolute() and fresh.is_absolute() and main!=fresh
        and main.resolve().is_relative_to(root.resolve()) and fresh.resolve().is_relative_to(root.resolve()),'Private authorized helper outputs')
    require(not any(p.is_symlink() for p in root.parents) and not root.is_symlink(),'No output symlinks')
    return r,auth,i

def context(r,auth,i,a):
    audit=a.phase=='fresh';cr=i['audit_capsule'] if audit else i['stage_capsule'];cap=Path(cr['path'])
    require(cap.is_absolute() and cap.is_dir() and not cap.is_symlink()
        and not any(p.is_symlink() for p in cap.rglob('*')),'Physical source/input capsule')
    manifest=read(cap/'CAPSULE.json',cr['manifest_sha256'])
    require(manifest['schema']=='warm_adaptation_capsule_v1' and manifest['scope']==i['scope']
        and manifest['kind']==('audit' if audit else 'training') and manifest['source_hashes']==i['source_hashes'],'Exact physical split source graph')
    inputs={'features.pt','targets.pt','PARENT.pt','PARENT_RESULT.json','PARENT_AUDIT.json'}
    if audit:inputs|={'query.pt','PARENT_QUERY_PREDICTION.npz'}
    require(set(manifest['files'])==inputs and {p.relative_to(cap).as_posix() for p in cap.rglob('*') if p.is_file()}==CODE|inputs|{'CAPSULE.json'},'Closed physical capsule; query truth absent')
    for name,h in {**manifest['source_hashes'],**manifest['files']}.items():require(sha(cap/name)==h,'Hash-bound physical code/input '+name)
    require(manifest['files']['features.pt']==i['scope_binding']['FIT_features_sha256']
        and manifest['files']['targets.pt']==i['scope_binding']['FIT_targets_sha256'],'Exact FIT input source')
    for field,name in [('checkpoint','PARENT.pt'),('result','PARENT_RESULT.json'),('saved_audit','PARENT_AUDIT.json')]:
        require(manifest['files'][name]==i['parent_binding'][field]['sha256'],'Signed actual parent '+field)
    if audit:require(manifest['files']['query.pt']==i['scope_binding']['query_features_sha256'],'Separate feature-query scope')
    env=read(i['environment_contract']['path'],i['environment_contract']['sha256'])
    require(i['environment_contract']['sha256']==i['study_binding']['environment_sha256'],'Runtime environment binding')
    sys.path.insert(0,str(cap));import research_worker as w
    require(Path(w.__file__).resolve()==cap/'research_worker.py' and sha(w.__file__)==i['source_hashes']['research_worker.py'],'Import the physical current worker')
    ctx=dict(intent=i,intent_sha256=digest(i),intent_file_sha256=a.request_sha256,binding=i['study_binding'],freeze=None,
        cap=cap,manifest=manifest,environment=env,engineering=True,audit=audit,device='cuda:0')
    # w.runtime performs the unchanged metadata guard before its first CUDA probe.
    ctx=w.data(w.runtime(ctx))
    return ctx,w

def run(a):
    r,auth,i=guard(a);out=Path(r['main_output_directory'] if a.phase=='main' else r['fresh_output_directory'])
    require(not out.exists(),'One unique helper execution; no retry');out.mkdir(parents=True,exist_ok=False)
    import psutil
    own=psutil.Process(os.getpid());identity={'pid':own.pid,'create_time':own.create_time(),'executable':own.exe(),'argv':own.cmdline()}
    identity['argv_sha256']=digest(identity['argv'])
    put(out/'IDENTITY.json',{'identity':identity,'phase':a.phase,'request_sha256':a.request_sha256,'authorization_sha256':a.authorization_sha256,
        'helper_sha256':sha(__file__),'optimizer_updates':0,'backward_calls':0,'scientific_updates':0})
    ctx,w=context(r,auth,i,a);torch=ctx['torch'];np=ctx['np'];e=ctx['modules']['adaptation_engine'];started=time.perf_counter()
    # Runtime imports/configuration precede instrumentation; these distinct
    # wrappers are never used for training, and any attempted operation fails.
    def no_step(*args,**kwargs):raise RuntimeError('Zero-entry helper forbids AdamW.step')
    def no_backward(*args,**kwargs):raise RuntimeError('Zero-entry helper forbids Tensor.backward')
    torch.optim.AdamW.step=no_step;torch.Tensor.backward=no_backward
    try:
        if a.phase=='main':
            session=w.construct(ctx);point=w.save_point(ctx,session,[],out)
            require(session.step==session.backward_calls==0,'No adaptation operation')
            report={'schema':'warm_zero_GPU_entry_main_result_v1','passed':True,'phase':'main','scope':i['scope'],'arm':i['arm'],
                'identity':identity,'source_hashes':i['source_hashes'],'request_sha256':a.request_sha256,'authorization_sha256':a.authorization_sha256,
                'stage0':point,'initial_state_binding':ctx['initial_state_binding'],'constructor_capacity':2,'actual_completed_steps':0,
                'optimizer_updates':0,'backward_calls':0,'scientific_updates':0,'query_features_physically_absent':True,
                'query_truth_physically_absent':True,'wall_seconds':time.perf_counter()-started,'automatic_retry':False}
            return put(out/'ZERO_ENTRY_MAIN_RESULT.json',report)
        main=read(a.main_result,a.main_result_sha256)
        require(main['passed'] and main['schema']=='warm_zero_GPU_entry_main_result_v1' and main['request_sha256']==a.request_sha256
            and main['source_hashes']==i['source_hashes'] and main['actual_completed_steps']==main['optimizer_updates']==main['backward_calls']==0
            and main['identity']['pid']!=identity['pid'],'One independently saved zero-step state, fresh process')
        point=main['stage0'];cp=point['checkpoint'];require(sha(cp['path'])==cp['sha256'],'Actual saved checkpoint file')
        saved=torch.load(cp['path'],map_location='cpu',weights_only=False)
        require(e.tree_hash(saved)==cp['complete_state_sha256'] and saved['session']['step']==0,'Full saved stage0 hash/clock')
        session=w.construct(ctx,saved);before=e.tree_hash(w.envelope(ctx,session,saved['trace']))
        require(before==cp['complete_state_sha256'],'Complete model/reference/optimizer/allRNG fresh restore exact')
        decoded,stats=w.decode_FIT(ctx,session)
        require(sha(point['FIT_decode']['path'])==point['FIT_decode']['sha256'],'FIT saved bytes')
        with np.load(point['FIT_decode']['path'],allow_pickle=False) as old:
            require(set(old.files)==set(decoded) and all(np.array_equal(old[k],v) for k,v in decoded.items()),'Fresh saved FIT decode byte-exact')
        require(w.read(point['statistics']['path'],point['statistics']['sha256'])==stats,'Fresh FIT/drift statistics exact')
        q=ctx['packets']['query'];x=q['raw_query_x22'].to('cuda:0')
        with torch.no_grad():
            singleton=torch.cat([session.predict(row[None,:]) for row in x]).detach().cpu().numpy()
            full=session.predict(x).detach().cpu().numpy();permuted=session.predict(x.flip(0)).flip(0).detach().cpu().numpy()
        require(np.isfinite(singleton).all() and (singleton>0).all(),'Finite query decode')
        require(np.allclose(singleton,full,rtol=2e-6,atol=1e-5) and np.allclose(full,permuted,rtol=2e-6,atol=1e-5),'Query singleton/batch/permutation contract')
        with np.load(ctx['cap']/'PARENT_QUERY_PREDICTION.npz',allow_pickle=False) as parent:
            require(set(parent.files)=={'query_ids','prediction'} and np.array_equal(parent['query_ids'],np.asarray(q['query_ids']))
                and np.array_equal(parent['prediction'],singleton),'Actual original GPU parent query prediction EXACT; no engineering tolerance substitution')
        require(e.tree_hash(w.envelope(ctx,session,saved['trace']))==before,'FIT/query decode preserved full model/reference/optimizer/allRNG state')
        pred=out/'stage0_query_prediction.npz';np.savez(pred,query_ids=np.asarray(q['query_ids']),prediction=singleton)
        report={'schema':'warm_zero_GPU_entry_fresh_saved_audit_v1','passed':True,'phase':'fresh','scope':i['scope'],'arm':i['arm'],'identity':identity,
            'source_hashes':i['source_hashes'],'main_result':{'path':a.main_result,'sha256':a.main_result_sha256},'checkpoint':cp,
            'request_sha256':a.request_sha256,'authorization_sha256':a.authorization_sha256,'actual_completed_steps':0,
            'constructor_capacity_unused':2,'optimizer_updates':0,'backward_calls':0,'scientific_updates':0,
            'full_saved_state_and_FIT_decode_exact':True,'same_GPU_parent_query_prediction_exact':True,
            'query_group_max_abs':float(np.max(np.abs(singleton-full))),'query_permutation_max_abs':float(np.max(np.abs(full-permuted))),
            'rtol':2e-6,'atol':1e-5,'evaluation_state_unchanged':True,'query_truth_physically_absent':True,
            'query_prediction':{'path':str(pred),'sha256':sha(pred),'ordered_query_ids_sha256':i['scope_binding']['ordered_query_ids_sha256']},
            'checked_chains':1,'checked_points':1,'does_not_claim_twelve_chain_pipeline_gate':True,'wall_seconds':time.perf_counter()-started,'automatic_retry':False}
        return put(out/'ZERO_ENTRY_FRESH_AUDIT.json',report)
    except BaseException as error:
        put(out/'FAILED.json',{'schema':'warm_zero_GPU_entry_failed_v1','passed':False,'phase':a.phase,'error_type':type(error).__name__,
            'error':str(error),'optimizer_updates':0,'backward_calls':0,'scientific_updates':0,'model_quality_result':None,'automatic_retry':False});raise

def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['main','fresh'],required=True)
    for name in ['request','request-sha256','authorization','authorization-sha256']:p.add_argument('--'+name,required=True)
    p.add_argument('--main-result');p.add_argument('--main-result-sha256');a=p.parse_args()
    require(a.phase!='fresh' or (a.main_result and a.main_result_sha256),'Actual main saved result hash required')
    print(json.dumps(run(a),ensure_ascii=False))
if __name__=='__main__':main()

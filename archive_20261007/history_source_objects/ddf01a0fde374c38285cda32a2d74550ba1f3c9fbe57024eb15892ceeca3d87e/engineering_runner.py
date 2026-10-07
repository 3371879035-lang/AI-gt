"""Bounded CUDA compatibility check, never a scientific stage receipt.

Actual fold0 SSL prefixes retain the declared6000 endpoint and are NOT released
to a learned head. Actual ordinary/random heads use legitimate own-FIT targets.
The two SSL-to-frozen-head transitions are separate explicit synthetic fixtures.
Every terminal is decoded again by a separate replay process with zero updates.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

CODE = ('feature_model.py','stage_engine.py','packet_contract.py',
        'research_worker.py','saved_audit.py','control_schema.py')

def require(ok, message):
    if not ok: raise ValueError(message)
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',',':'), allow_nan=False).encode()).hexdigest()
def read(path, expected):
    path=Path(path)
    require(path.is_absolute() and path.is_file() and not path.is_symlink(), 'Physical absolute metadata')
    require(sha(path)==expected, 'Metadata SHA256 mismatch')
    return json.loads(path.read_text(encoding='utf-8-sig'))
def write(path, value):
    path=Path(path); require(not path.exists(), 'Preserve engineering output')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        f.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')

def setup(args):
    authority=read(args.authority,args.authority_sha)
    require(authority['schema']=='feature_root_bounded_CUDA_engineering_admission_v1'
        and authority['engineering_execution_authorized'] is True
        and authority['scientific_launch_authorized'] is False, 'Engineering-only root admission')
    require(authority['max_actual_optimizer_updates']==40 and args.mode in ('ssl','head','synthetic','replay'), 'Fixed engineering budget')
    require(sha(__file__)==authority['runner_source_sha256'], 'Engineering runner source')
    root=Path(args.capsule).resolve()
    manifest=read(root/'CAPSULE.json',args.capsule_sha)
    require(manifest['scope']=='repeat_f0_inner' and manifest['simulation_only'] is False, 'Actual fold0 raw capsule')
    require(manifest['source_hashes']==authority['source_hashes'], 'Same actual production sources')
    stage=manifest['stage']
    require(args.capsule_sha==authority['capsule_manifest_sha256_by_stage'][stage], 'Root admitted exact physical capsule')
    kinds={'features'} if stage=='ssl' else {'features','targets','query'}
    expected=set(CODE)|{'CAPSULE.json'}|{k+'.pt' for k in kinds}
    require(set(manifest['packets'])==kinds and
        {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}==expected
        and not any(p.is_symlink() for p in root.rglob('*')), 'Strict stage file whitelist')
    for name in CODE: require(sha(root/name)==authority['source_hashes'][name], 'Source changed')
    for item in manifest['packets'].values(): require(sha(root/item['file'])==item['sha256'], 'Packet changed')
    require(args.mode!='head' or stage=='head', 'Actual heads require FIT-labeled capsule')
    require(args.mode not in ('ssl','synthetic') or stage=='ssl', 'SSL/synthetic use features-only capsule')
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[name]='2'
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    require(sys.flags.utf8_mode and sys.flags.dont_write_bytecode, 'UTF8 and no bytecode')
    sys.path.insert(0,str(root))
    import torch
    import numpy as np
    import feature_model as model
    import stage_engine as engine
    import packet_contract as packets
    import research_worker as worker
    for name,module in [('feature_model',model),('stage_engine',engine),('packet_contract',packets),('research_worker',worker)]:
        require(Path(module.__file__).resolve()==root/(name+'.py'), 'Actual capsule import')
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    observed=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
        torch_cuda_runtime=torch.version.cuda,platform=sys.platform,threads=torch.get_num_threads(),
        interop_threads=torch.get_num_interop_threads(),deterministic_algorithms=torch.are_deterministic_algorithms_enabled())
    require(observed==authority['runtime'], 'Actual CUDA runtime contract')
    require(torch.cuda.is_available() and torch.cuda.device_count()==1, 'Dedicated single GPU; no CPU fallback')
    torch.cuda.set_device(0)
    return dict(authority=authority,authority_sha=args.authority_sha,manifest=manifest,root=root,
        torch=torch,np=np,e=engine,w=worker,pc=packets,runtime=observed)

def actual_data(ctx):
    records=ctx['manifest']['packets'];p=ctx['pc']
    values={k:p.load(ctx['root']/v['file'],v['sha256'],k) for k,v in records.items()}
    if 'targets' in values:
        require(values['features']['fit_ids']==values['targets']['fit_ids'], 'Actual ordered FIT targets')
        require(not set(values['features']['fit_ids'])&set(values['query']['query_ids']), 'Actual query disjoint')
    features=values['features']
    binding=dict(freeze_sha256=ctx['authority_sha'],source_sha256=digest(ctx['manifest']['source_hashes']),
        packet_sha256=records['features']['sha256'],scope='repeat_f0_inner',
        ordered_FIT_ids_sha256=features['ordered_ids_sha256'])
    result=dict(x=features['raw_fit_x22'].cuda(),ids=features['fit_ids'],binding=binding)
    if 'targets' in values:
        result.update(y=values['targets']['fit_y_physical'].cuda(),
            query=values['query']['raw_query_x22'].cuda(),query_ids=values['query']['query_ids'])
    return result

def synthetic_data(ctx):
    t=ctx['torch'];g=t.Generator(device='cpu').manual_seed(701103)
    x=t.randn((32,22),generator=g,dtype=t.float64);x[:,21]=(t.arange(32)%2).double()
    y=t.exp(.05*x[:,:2])*t.tensor([250.,120.],dtype=t.float64)
    query=x[:7].clone();query[:,0]+=1.;ids=['SYNTHETIC_FIT_'+str(i) for i in range(32)]
    return dict(x=x.cuda(),y=y.cuda(),query=query.cuda(),ids=ids,
        query_ids=['SYNTHETIC_QUERY_'+str(i) for i in range(7)],
        binding=dict(freeze_sha256=ctx['authority_sha'],source_sha256=digest(ctx['manifest']['source_hashes']),
            packet_sha256=ctx['e'].tree_hash(x),scope='synthetic_engineering_only',
            ordered_FIT_ids_sha256=hashlib.sha256('\n'.join(ids).encode()).hexdigest()))

def construct(ctx,data,kind,arm,ssl_state=None):
    e=ctx['e'];seed=701104
    if kind=='ssl': return e.UnlabeledPretrainer(data['x'],data['ids'],data['binding'],arm,seed,declared_ssl_updates=6000)
    rep=boundary=None
    if ssl_state is not None:
        ssl=e.UnlabeledPretrainer(data['x'],data['ids'],data['binding'],arm,seed,declared_ssl_updates=2)
        ssl.restore(ssl_state['session']);ctx['w'].restore_modes(ssl,ssl_state['modes'])
        rep,boundary=ssl.release_frozen_representation()
    ceiling=3 if data['binding']['scope']=='synthetic_engineering_only' else 20000
    return e.SupervisedSession(data['x'],data['y'],data['ids'],data['binding'],arm,seed,
        representation=rep,ssl_boundary=boundary,declared_head_ceiling=ceiling)

def decode(ctx,session,data,kind):
    t=ctx['torch'];e=ctx['e'];w=ctx['w']
    before=e.tree_hash(session.snapshot());modes=w.mode_state(session)
    for net in w.nets(session).values():net.eval()
    with t.no_grad():
        if kind=='ssl':
            decoded=dict(fit_ids=ctx['np'].asarray(data['ids']),
                embedding=t.cat([session.net.encode(x[None,:]) for x in data['x']]).cpu().numpy(),
                projection=t.cat([session.net.project(x[None,:]) for x in data['x']]).cpu().numpy())
        else:
            decoded=dict(fit_ids=ctx['np'].asarray(data['ids']),
                FIT_prediction=t.cat([session.predict(x[None,:]) for x in data['x']]).cpu().numpy(),
                query_ids=ctx['np'].asarray(data['query_ids']),
                prediction=t.cat([session.predict(x[None,:]) for x in data['query']]).cpu().numpy())
    w.restore_modes(session,modes)
    require(e.tree_hash(session.snapshot())==before and e.tree_hash(w.mode_state(session))==e.tree_hash(modes), 'Decode changes complete state')
    require(all(ctx['np'].isfinite(v).all() for k,v in decoded.items() if 'ids' not in k), 'Nonfinite engineering decode')
    return decoded

def execute(ctx,args):
    output=Path(args.output);require(output.is_absolute() and not output.exists(), 'Unique engineering output')
    output.mkdir(parents=True)
    t=ctx['torch'];e=ctx['e'];w=ctx['w'];np=ctx['np']
    write(output/'IDENTITY.json',w.own_identity())
    counts={'optimizer_updates':0,'backward_calls':0};old_step=t.optim.AdamW.step;old_back=t.Tensor.backward
    def step(opt,*a,**kw):
        v=old_step(opt,*a,**kw);counts['optimizer_updates']+=1
        require(counts['optimizer_updates']<=40,'Engineering update cap');return v
    def back(tensor,*a,**kw):counts['backward_calls']+=1;return old_back(tensor,*a,**kw)
    t.optim.AdamW.step=step;t.Tensor.backward=back
    checked=[];started=time.perf_counter();step_costs=[]
    def timed_update(session):
        t.cuda.synchronize();begin=time.perf_counter()
        item=session.update();t.cuda.synchronize()
        step_costs.append(time.perf_counter()-begin);return item
    try:
        data=synthetic_data(ctx) if args.mode=='synthetic' else actual_data(ctx)
        arms=('identity_ssl_frozen','marginal_ssl_frozen') if args.mode in ('ssl','synthetic') else ('scratch_mae','random_frozen')
        for arm in arms:
            ssl_state=None;kind='ssl' if args.mode=='ssl' else 'head'
            if args.mode=='synthetic':
                ssl=e.UnlabeledPretrainer(data['x'],data['ids'],data['binding'],arm,701104,declared_ssl_updates=2)
                for _ in range(2):timed_update(ssl)
                ssl.release_frozen_representation()
                ssl_state=dict(session=ssl.snapshot(),modes=w.mode_state(ssl))
            session=construct(ctx,data,kind,arm,ssl_state)
            for _ in range(2):timed_update(session)
            resume=dict(session=session.snapshot(),modes=w.mode_state(session))
            expected_item=timed_update(session);expected=session.snapshot();expected_modes=w.mode_state(session)
            restored=construct(ctx,data,kind,arm,ssl_state)
            restored.restore(resume['session']);w.restore_modes(restored,resume['modes'])
            require(e.tree_hash(restored.snapshot())==e.tree_hash(resume['session'])
                and e.tree_hash(w.mode_state(restored))==e.tree_hash(resume['modes']), 'Disk-ready state restore')
            actual_item=timed_update(restored)
            require(actual_item==expected_item and e.tree_hash(restored.snapshot())==e.tree_hash(expected)
                and e.tree_hash(w.mode_state(restored))==e.tree_hash(expected_modes), 'Continuous/resumed next update differs')
            require(kind!='head' or not restored.frozen or all(p.grad is None for p in restored.rep.parameters()), 'Frozen representation has label gradient')
            payload=dict(schema='feature_bounded_CUDA_engineering_complete_state_v1',
                runner_sha256=sha(__file__),authority_sha256=ctx['authority_sha'],mode=args.mode,kind=kind,arm=arm,
                session=restored.snapshot(),modes=w.mode_state(restored),ssl_state=ssl_state)
            path=output/(arm+'.pt');t.save(payload,path)
            decode_begin=time.perf_counter();decoded=decode(ctx,restored,data,kind)
            decode_seconds=time.perf_counter()-decode_begin
            npz=output/(arm+'.npz');np.savez(npz,**decoded)
            checked.append(dict(arm=arm,kind=kind,mode=args.mode,logical_terminal_step=restored.step,
                checkpoint=dict(path=str(path),sha256=sha(path),complete_state_sha256=e.tree_hash(payload)),
                decode=dict(path=str(npz),sha256=sha(npz)),decode_seconds=decode_seconds,continuous_vs_resume_exact=True))
        require(counts['optimizer_updates']==counts['backward_calls']==(12 if args.mode=='synthetic' else 8), 'Actual engineering hook ledger')
        write(output/'RESULT.json',dict(schema='feature_bounded_CUDA_engineering_execution_v1',passed=True,
            scientific_updates=0,engineering_counts=counts,mode=args.mode,query_truth_read=False,
            source_hashes=ctx['manifest']['source_hashes'],authority_sha256=ctx['authority_sha'],runtime=ctx['runtime'],
            elapsed_seconds=time.perf_counter()-started,max_allocated_cuda_bytes=t.cuda.max_memory_allocated(),
            checked=checked,step_seconds=step_costs,short_engineering_sample_is_not_sustained_parallel_throughput=True,
            synthetic_transition_is_not_actual_6000_SSL_boundary=args.mode=='synthetic',
            actual_SSL_prefix_not_completed_or_released=args.mode=='ssl'))
    except BaseException as error:
        write(output/'FAILED.json',dict(passed=False,error_type=type(error).__name__,error=str(error),counts=counts,scientific_updates=0))
        raise
    finally:t.optim.AdamW.step=old_step;t.Tensor.backward=old_back

def replay(ctx,args):
    receipt=read(args.receipt,args.receipt_sha)
    require(receipt['passed'] and receipt['authority_sha256']==ctx['authority_sha']
        and receipt['source_hashes']==ctx['manifest']['source_hashes'], 'Actual engineering receipt')
    t=ctx['torch'];e=ctx['e'];w=ctx['w'];np=ctx['np']
    def forbidden(*a,**kw):raise RuntimeError('Fresh replay cannot update or backpropagate')
    t.optim.AdamW.step=forbidden;t.Tensor.backward=forbidden
    data=synthetic_data(ctx) if receipt['mode']=='synthetic' else actual_data(ctx)
    checked=[]
    for record in receipt['checked']:
        ref=record['checkpoint'];require(sha(ref['path'])==ref['sha256'],'Saved state bytes')
        state=t.load(ref['path'],map_location='cpu',weights_only=False)
        require(e.tree_hash(state)==ref['complete_state_sha256'] and state['authority_sha256']==ctx['authority_sha'], 'Saved complete state digest')
        session=construct(ctx,data,state['kind'],state['arm'],state['ssl_state'])
        session.restore(state['session']);w.restore_modes(session,state['modes'])
        require(e.tree_hash(session.snapshot())==e.tree_hash(state['session'])
            and e.tree_hash(w.mode_state(session))==e.tree_hash(state['modes']), 'Fresh disk optimizer/RNG/modes/grads exact')
        decoded=decode(ctx,session,data,state['kind']);ref=record['decode']
        require(sha(ref['path'])==ref['sha256'],'Saved decode bytes')
        with np.load(ref['path'],allow_pickle=False) as saved:
            require(set(saved.files)==set(decoded) and all(np.array_equal(saved[k],v) for k,v in decoded.items()),'Fresh GPU decode exact')
        grouping=None
        if state['kind']=='head':
            before=e.tree_hash(session.snapshot());modes=w.mode_state(session)
            for net in w.nets(session).values():net.eval()
            g=t.Generator(device='cpu').manual_seed(701105)
            permutation=t.randperm(len(data['query']),generator=g)
            with t.no_grad():
                batch=session.predict(data['query']).cpu().numpy()
                shuffled=session.predict(data['query'][permutation.to(data['query'].device)]).cpu().numpy()
                shuffled=shuffled[np.argsort(permutation.numpy())]
            w.restore_modes(session,modes)
            require(np.allclose(decoded['prediction'],batch,rtol=2e-6,atol=1e-5)
                and np.allclose(batch,shuffled,rtol=2e-6,atol=1e-5), 'Query grouping/permutation changes predictions')
            require(e.tree_hash(session.snapshot())==before and e.tree_hash(w.mode_state(session))==e.tree_hash(modes),'Grouping changes FIT/optimizer/RNG/modes/grads')
            grouping=dict(relative_tolerance=2e-6,absolute_tolerance=1e-5,
                maximum_singleton_batch_absolute_difference=float(np.abs(decoded['prediction']-batch).max()),
                maximum_permutation_absolute_difference=float(np.abs(shuffled-batch).max()),complete_state_unchanged=True)
        checked.append(dict(arm=state['arm'],complete_state_exact=True,fresh_decoder_exact=True,querygroup=grouping))
    write(args.output,dict(schema='feature_bounded_CUDA_engineering_fresh_replay_v1',passed=True,
        receipt_sha256=args.receipt_sha,authority_sha256=ctx['authority_sha'],source_hashes=ctx['manifest']['source_hashes'],
        actual_optimizer_updates=0,actual_backward_calls=0,query_truth_read=False,checked=checked,identity=w.own_identity()))

def main():
    p=argparse.ArgumentParser();p.add_argument('--authority',required=True);p.add_argument('--authority-sha',required=True)
    p.add_argument('--capsule',required=True);p.add_argument('--capsule-sha',required=True)
    p.add_argument('--mode',choices=['ssl','head','synthetic','replay'],required=True);p.add_argument('--output',required=True)
    p.add_argument('--receipt');p.add_argument('--receipt-sha');args=p.parse_args()
    ctx=setup(args)
    replay(ctx,args) if args.mode=='replay' else execute(ctx,args)

if __name__=='__main__':main()

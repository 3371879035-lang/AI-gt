"""One hash-bound feature-only SSL or physical FIT-head segment.

This file launches no process and performs no transport. Research requires an
actual root-reviewed source/environment freeze. Tiny fixtures are explicitly
synthetic, CPU-only and cannot satisfy the scientific SSL6000 receipt contract.
"""
from __future__ import annotations
import argparse
import copy
import ctypes
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import time

SOURCE_FILES = ('feature_model.py','stage_engine.py','packet_contract.py',
                'research_worker.py','saved_audit.py','control_schema.py')
PACKET_FILES = {'features':'features.pt','targets':'targets.pt','query':'query.pt'}
STUDY_KEYS = {'proposal_sha256','source_bundle_sha256','environment_sha256','raw_coordinate_amendment_sha256'}
FIT_KEYS = {'FIT_features_sha256','ordered_FIT_ids_sha256'}
HEAD_KEYS = FIT_KEYS|{'FIT_targets_sha256','query_features_sha256','ordered_query_ids_sha256'}
SCOPES = tuple('repeat_f%d_inner'%i for i in range(3))
ARMS = ('scratch_mae','random_frozen','identity_ssl_frozen','marginal_ssl_frozen')
SIM_SCOPE = 'synthetic_engineering_only'
INTENT_KEYS = {'schema','simulation_only','launch_authorized','ordinal','chain_id','scope','arm','stage','seed',
    'start_step','target_step','study_binding','scope_binding','parent_checkpoint_sha256',
    'ssl_boundary_checkpoint_sha256','threads_per_worker','primary_gate_required_for_deeper',
    'target_is_administrative_not_learned_stop','capsule','environment_contract','parent_checkpoint',
    'ssl_boundary_checkpoint','output_dir'}

def require(ok,message):
    if not ok:raise ValueError(message)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def hash64(value):return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)
def ids_sha(ids):return hashlib.sha256('\n'.join(ids).encode()).hexdigest()
def read(path,expected=None):
    path=Path(path);require(path.is_absolute() and path.is_file() and not path.is_symlink(),'Absolute physical metadata')
    if expected is not None:require(sha(path)==expected,'Metadata bytes changed '+str(path))
    return json.loads(path.read_text(encoding='utf-8-sig'))
def ref(path,complete_state_sha256=None):
    value={'path':str(Path(path)),'sha256':sha(path)}
    if complete_state_sha256 is not None:value['complete_state_sha256']=complete_state_sha256
    return value
def write_new(path,value):
    path=Path(path);require(not path.exists(),'Preserve existing output '+str(path));path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8',newline='\n') as stream:stream.write(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    return sha(path)

def own_identity():
    if os.name=='nt':
        kernel=ctypes.WinDLL('kernel32',use_last_error=True);kernel.GetCurrentProcess.restype=ctypes.c_void_p
        kernel.GetProcessTimes.argtypes=[ctypes.c_void_p]+[ctypes.POINTER(ctypes.c_uint64)]*4
        values=[ctypes.c_uint64() for _ in range(4)]
        require(bool(kernel.GetProcessTimes(kernel.GetCurrentProcess(),*[ctypes.byref(v) for v in values])),'Own creation identity unavailable')
        created=(values[0].value-116444736000000000)/1e7
    elif sys.platform.startswith('linux'):
        fields=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()
        created=time.time()-time.clock_gettime(time.CLOCK_BOOTTIME)+int(fields[19])/os.sysconf('SC_CLK_TCK')
    else:raise ValueError('Admitted portable platforms are Windows/Linux')
    return {'pid':os.getpid(),'create_time':created,'exe':str(Path(sys.executable).resolve()),
            'cmdline':list(getattr(sys,'orig_argv',sys.argv))}

def validate_context(intent_path,intent_sha,freeze_path,freeze_sha,device,entry='research_worker.py'):
    require(hash64(intent_sha) and hash64(freeze_sha),'Actual CLI SHA256 values')
    intent=read(intent_path,intent_sha);freeze=read(freeze_path,freeze_sha)
    require(set(intent)==INTENT_KEYS and intent['schema']=='feature_stage_launch_intent_v1','Closed controller intent')
    require(freeze['schema']=='feature_stage_source_freeze_v1' and freeze['status']=='valid','Independent valid source freeze')
    require(type(freeze['simulation_only']) is bool and intent['simulation_only']==freeze['simulation_only'],'Explicit same simulation mode')
    synthetic=freeze['simulation_only']
    require(set(freeze['study_binding'])==STUDY_KEYS and all(hash64(v) for v in freeze['study_binding'].values()),'Freeze non-self-referential bindings')
    binding=dict(freeze['study_binding'],freeze_sha256=freeze_sha)
    require(intent['study_binding']==binding,'Actual file freeze/source/proposal/environment identity')
    require(intent['arm'] in ARMS and intent['stage'] in ('ssl','head'),'Declared stage/arm')
    require(intent['scope'] in ((SIM_SCOPE,) if synthetic else SCOPES),'Engineering cannot alias a scientific scope')
    require(intent['chain_id']==intent['scope']+'__'+intent['arm'],'Exact paired chain name')
    require(intent['seed']==freeze['seeds'][intent['scope']] and type(intent['seed']) is int,'Frozen paired seed')
    require(type(intent['start_step']) is int and type(intent['target_step']) is int and 0<=intent['start_step']<intent['target_step'],'Positive exact segment')
    require(intent['threads_per_worker']==freeze['threads_per_worker']==2 and intent['target_is_administrative_not_learned_stop'] is True,'Fixed threads and endpoint interpretation')
    require(intent['launch_authorized'] is (not synthetic),'No fixture/live authority promotion')
    require(device==('cpu' if synthetic else 'cuda:0'),'No research CPU fallback or synthetic CUDA context')
    keys=FIT_KEYS if intent['stage']=='ssl' else HEAD_KEYS
    require(set(intent['scope_binding'])==keys,'Stage-specific closed packet/ID identity')
    require(intent['scope_binding']=={k:freeze['scopes'][intent['scope']][k] for k in keys},'Frozen exact own-FIT scope')
    ssl_target=freeze.get('engineering_SSL_target',2) if synthetic else 6000
    head_targets=freeze.get('engineering_head_targets',[2,3]) if synthetic else [6000,12000,20000]
    if intent['stage']=='ssl':
        require(intent['arm'] in ARMS[2:] and intent['target_step']==ssl_target,'Only fixed SSL endpoint')
        require(synthetic or intent['start_step']==0,'No partial SSL research receipt')
        require(intent['ssl_boundary_checkpoint'] is None and intent['ssl_boundary_checkpoint_sha256'] is None,'SSL cannot import a head boundary')
    else:require(intent['target_step'] in head_targets,'Prospective head target only')
    require(intent['primary_gate_required_for_deeper']==(intent['target_step']>6000),'Continuation dispatch flag')
    for key in ('parent_checkpoint','ssl_boundary_checkpoint'):
        item=intent[key];expected=intent[key+'_sha256']
        require((item is None and expected is None) or (isinstance(item,dict) and set(item)=={'path','sha256'} and item['sha256']==expected and hash64(expected)),'Closed checkpoint reference '+key)
    require((intent['start_step']==0)==(intent['parent_checkpoint'] is None),'Continuation requires actual terminal parent')
    require((intent['stage']=='head' and intent['arm'] in ARMS[2:])==(intent['ssl_boundary_checkpoint'] is not None),'Only learned-frozen heads import fixed SSL boundary')
    capsule_ref=intent['capsule'];require(set(capsule_ref)=={'path','manifest_sha256'},'Closed capsule descriptor')
    require(capsule_ref==freeze['stage_capsules'][intent['scope']][intent['stage']],'Frozen physical stage capsule')
    capsule=Path(capsule_ref['path']);require(capsule.is_absolute() and capsule.is_dir() and not capsule.is_symlink(),'Absolute physical capsule')
    require(not any(q.is_symlink() for q in capsule.rglob('*')),'Reject every capsule symlink before inventory')
    manifest=read(capsule/'CAPSULE.json',capsule_ref['manifest_sha256'])
    require(set(manifest)=={'schema','stage','scope','simulation_only','source_hashes','packets'} and manifest['schema']=='feature_stage_capsule_v1','Closed capsule manifest')
    require((manifest['stage'],manifest['scope'],manifest['simulation_only'])==(intent['stage'],intent['scope'],synthetic),'Capsule stage/scope/mode')
    sources=manifest['source_hashes'];require(set(sources)==set(SOURCE_FILES) and sources==freeze['source_hashes'],'Exactly six frozen sources')
    require(digest(sources)==binding['source_bundle_sha256'],'Actual six-source canonical bundle')
    for name,expected in sources.items():require(sha(capsule/name)==expected,'Actual source '+name)
    kinds={'features'} if intent['stage']=='ssl' else {'features','targets','query'}
    require(set(manifest['packets'])==kinds,'SSL physically has features only')
    expected_files=set(SOURCE_FILES)|{'CAPSULE.json'}|{PACKET_FILES[k] for k in kinds}
    require({q.relative_to(capsule).as_posix() for q in capsule.rglob('*') if q.is_file()}==expected_files,'Strict physical stage whitelist')
    for kind in kinds:
        item=manifest['packets'][kind]
        require(set(item)=={'file','sha256','ordered_ids_sha256'} and item['file']==PACKET_FILES[kind],'Closed packet reference '+kind)
        require(sha(capsule/item['file'])==item['sha256'],'Actual packet bytes '+kind)
        k={'features':'FIT_features_sha256','targets':'FIT_targets_sha256','query':'query_features_sha256'}[kind]
        idkey='ordered_query_ids_sha256' if kind=='query' else 'ordered_FIT_ids_sha256'
        require(item['sha256']==intent['scope_binding'][k] and item['ordered_ids_sha256']==intent['scope_binding'][idkey],'Actual ordered scoped packet '+kind)
    env_ref=intent['environment_contract'];require(set(env_ref)=={'path','sha256'} and env_ref==freeze['environment_contract'],'Frozen environment descriptor')
    environment=read(env_ref['path'],env_ref['sha256']);require(env_ref['sha256']==binding['environment_sha256'],'Environment file bytes')
    if not synthetic:
        approval=freeze['root_source_review'];require(set(approval)=={'path','sha256'},'Actual root source approval')
        review=read(approval['path'],approval['sha256'])
        require(review['schema']=='feature_stage_root_source_review_v1' and review['passed'] is True and review['research_launch_authorized'] is True,'Source code is not scientific launch authority')
        require(review['source_hashes']==sources and review['study_binding']==freeze['study_binding'] and review['scopes']==freeze['scopes'],'Root exact source/environment/scopes')
    require(Path(__file__).resolve()==capsule/'research_worker.py','Execute real frozen worker source')
    require(Path(sys.argv[0]).resolve()==capsule/entry,'Actual frozen CLI entry')
    require(not Path(freeze_path).resolve().is_relative_to(capsule.resolve()),'Freeze metadata outside stage capsule')
    return {'intent':intent,'intent_sha256':digest(intent),'intent_file_sha256':intent_sha,'freeze':freeze,'freeze_sha256':freeze_sha,
        'capsule':capsule,'manifest':manifest,'environment':environment,'device':device,'synthetic':synthetic}

def runtime(ctx):
    require(sys.flags.utf8_mode and sys.flags.dont_write_bytecode,'UTF8 and -B')
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='2'
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    require(os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8','Frozen deterministic CUDA workspace')
    sys.path.insert(0,str(ctx['capsule']))
    import torch
    import numpy as np
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    expected=ctx['environment']
    require(expected['schema']=='feature_stage_environment_v1','Exact environment contract schema')
    observed={'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,
              'torch_cuda_runtime':torch.version.cuda,'platform':sys.platform,'threads':torch.get_num_threads(),
              'interop_threads':torch.get_num_interop_threads(),'deterministic_algorithms':torch.are_deterministic_algorithms_enabled()}
    require(expected['runtime']==observed,'Python/package/runtime/thread/determinism version guard')
    random.seed(ctx['intent']['seed']);np.random.seed(ctx['intent']['seed']%(2**32));torch.manual_seed(ctx['intent']['seed'])
    if ctx['device']=='cpu':require(not torch.cuda.is_initialized(),'CPU engineering cannot initialize CUDA')
    else:
        require(torch.cuda.is_available() and torch.cuda.device_count()==1,'One scoped CUDA device; no CPU fallback')
        torch.cuda.set_device(0)
    modules={name:importlib.import_module(name) for name in ('feature_model','stage_engine','packet_contract','control_schema')}
    for name,module in modules.items():require(Path(module.__file__).resolve()==ctx['capsule']/(name+'.py'),'No external module alias '+name)
    ctx.update(torch=torch,np=np,modules=modules)
    return ctx

def packets(ctx):
    pc=ctx['modules']['packet_contract'];torch=ctx['torch'];items={}
    for kind,reference in ctx['manifest']['packets'].items():
        q=ctx['capsule']/reference['file']
        if not ctx['synthetic']:value=pc.load(q,reference['sha256'],kind)
        else:
            value=torch.load(q,map_location='cpu',weights_only=True)
            keys={'features':pc.FEATURE_KEYS,'targets':pc.TARGET_KEYS,'query':pc.QUERY_KEYS}[kind]
            schemas={'features':'feature_SSL_raw_FIT_packet_v1','targets':'feature_head_FIT_target_packet_v1','query':'feature_saved_query_features_v1'}
            require(set(value)==keys and value['scope']==SIM_SCOPE and value['schema']==schemas[kind],'Synthetic closed packet cannot alias real IDs')
            idkey='query_ids' if kind=='query' else 'fit_ids';ids=value[idkey]
            require(len(ids)>=2 and len(set(ids))==len(ids) and all(isinstance(s,str) and s.startswith('SYNTHETIC_') for s in ids),'Explicit synthetic identities')
            name={'features':'raw_fit_x22','targets':'fit_y_physical','query':'raw_query_x22'}[kind];x=value[name]
            require(x.dtype==torch.float64 and x.device.type=='cpu' and x.shape==(len(ids),2 if kind=='targets' else 22) and bool(torch.isfinite(x).all()),'Finite synthetic CPU FP64 tensor')
            require(pc.ids_sha(ids)==value['ordered_ids_sha256']==reference['ordered_ids_sha256'] and pc.tensor_sha(x)==value['tensor_sha256'],'Synthetic exact identities')
            if kind=='targets':require(bool((x>0).all()) and value['target_names']==['tap_iron','tap_time_len'],'Synthetic positive physical FIT-only labels')
            else:require(value['feature_names']==pc.FIELDS and value['coordinate_contract']==pc.COORDINATES and bool(((x[:,21]==0)|(x[:,21]==1)).all()),'Synthetic raw coordinate contract')
            require(value['provenance'].get('synthetic_engineering_only') is True,'Explicit synthetic provenance')
        require(value['scope']==ctx['intent']['scope'],'Loaded packet scope')
        items[kind]=value
    if ctx['intent']['stage']=='head':
        require(items['features']['fit_ids']==items['targets']['fit_ids'],'Literal FIT target order')
        require(not set(items['features']['fit_ids'])&set(items['query']['query_ids']),'Query/FIT IDs disjoint')
    ctx['packets']=items
    ctx['engine_binding']={'freeze_sha256':ctx['freeze_sha256'],'source_sha256':ctx['intent']['study_binding']['source_bundle_sha256'],
        'packet_sha256':ctx['intent']['scope_binding']['FIT_features_sha256'],'scope':ctx['intent']['scope'],
        'ordered_FIT_ids_sha256':ctx['intent']['scope_binding']['ordered_FIT_ids_sha256']}
    return ctx

def nets(session):return {'net':session.net} if hasattr(session,'net') else {'representation':session.rep,'head':session.head}
def mode_state(session):
    modes={};requires={};grads={}
    for prefix,net in nets(session).items():
        modes.update({prefix+'.'+k:bool(v.training) for k,v in net.named_modules()})
        for k,p in net.named_parameters():
            name=prefix+'.'+k;requires[name]=bool(p.requires_grad);grads[name]=None if p.grad is None else p.grad.detach().cpu().clone()
    return {'module_training_modes':modes,'parameter_requires_grad':requires,'parameter_grads':grads}
def restore_modes(session,value):
    for prefix,net in nets(session).items():
        for k,module in net.named_modules():module.training=value['module_training_modes'][prefix+'.'+k]
        for k,p in net.named_parameters():
            name=prefix+'.'+k;p.requires_grad_(value['parameter_requires_grad'][name]);g=value['parameter_grads'][name]
            p.grad=None if g is None else g.to(device=p.device,dtype=p.dtype).clone()
def envelope(ctx,session,trace,ledger):
    return {'schema':'feature_stage_worker_complete_state_v1','study_binding':copy.deepcopy(ctx['intent']['study_binding']),
        'scope_binding':copy.deepcopy(ctx['intent']['scope_binding']),'intent':copy.deepcopy(ctx['intent']),
        'source_hashes':copy.deepcopy(ctx['manifest']['source_hashes']),'session':session.snapshot(),
        'runtime_state':mode_state(session),'trace':copy.deepcopy(trace),'ledger':copy.deepcopy(ledger)}
def checkpoint_value(ctx,reference):
    read_path=Path(reference['path']);require(read_path.is_absolute() and not read_path.is_symlink() and sha(read_path)==reference['sha256'],'Actual saved disk state')
    value=ctx['torch'].load(read_path,map_location='cpu',weights_only=False)
    require(value['schema']=='feature_stage_worker_complete_state_v1' and value['study_binding']==ctx['intent']['study_binding']
        and value['source_hashes']==ctx['manifest']['source_hashes'],'Checkpoint source/freeze/environment')
    require(value['session']['binding']==ctx['engine_binding'],'Checkpoint raw-FIT engine binding')
    old=value['intent'];new=ctx['intent']
    for key in ('scope','arm','seed','simulation_only'):require(old[key]==new[key],'Checkpoint chain identity '+key)
    require(value['ledger']['cumulative_updates']==value['ledger']['cumulative_backward_calls']==value['session']['step']==value['session']['backward_calls'],'Actual cumulative checkpoint ledger')
    return value

def construct(ctx,state=None):
    e=ctx['modules']['stage_engine'];i=ctx['intent'];p=ctx['packets'];device=ctx['device']
    x=p['features']['raw_fit_x22'].to(device);ids=p['features']['fit_ids'];b=ctx['engine_binding']
    if i['stage']=='ssl':
        budget=ctx['freeze'].get('engineering_SSL_target',2) if ctx['synthetic'] else 6000
        session=e.UnlabeledPretrainer(x,ids,b,i['arm'],i['seed'],declared_ssl_updates=budget)
    else:
        representation=boundary=None
        if i['arm'] in ARMS[2:]:
            saved=checkpoint_value(ctx,i['ssl_boundary_checkpoint'])
            require(saved['intent']['stage']=='ssl' and saved['intent']['target_step']==saved['session']['step'],'Only complete actual SSL terminal')
            budget=ctx['freeze'].get('engineering_SSL_target',2) if ctx['synthetic'] else 6000
            require(saved['session']['step']==budget and saved['session']['declared_ssl_updates']==budget,'No early SSL selection or fake endpoint')
            ssl=e.UnlabeledPretrainer(x,ids,b,i['arm'],i['seed'],declared_ssl_updates=budget)
            ssl.restore(saved['session']);restore_modes(ssl,saved['runtime_state'])
            require(e.tree_hash(ssl.snapshot())==e.tree_hash(saved['session']) and e.tree_hash(mode_state(ssl))==e.tree_hash(saved['runtime_state']),'SSL full restore before transition')
            representation,boundary=ssl.release_frozen_representation()
        ceiling=ctx['freeze'].get('engineering_head_ceiling',3) if ctx['synthetic'] else 20000
        session=e.SupervisedSession(x,p['targets']['fit_y_physical'].to(device),ids,b,i['arm'],i['seed'],
            representation=representation,ssl_boundary=boundary,declared_head_ceiling=ceiling)
    if state is not None:
        require(state['intent']['stage']==i['stage'] and state['scope_binding']==i['scope_binding'],'Resume same stage and all packet hashes')
        session.restore(state['session']);restore_modes(session,state['runtime_state'])
        require(e.tree_hash(session.snapshot())==e.tree_hash(state['session']) and e.tree_hash(mode_state(session))==e.tree_hash(state['runtime_state']),'Complete optimizer/RNG/mode/gradient restore exact')
    return session

def grad_norm(ctx,module):
    torch=ctx['torch'];values=[p.grad.detach().double().square().sum() for p in module.parameters() if p.grad is not None]
    return float(torch.stack(values).sum().sqrt()) if values else 0.0

def ssl_statistics(ctx,session):
    torch=ctx['torch'];m=ctx['modules']['feature_model'];e=ctx['modules']['stage_engine']
    before=e.tree_hash(session.snapshot());modes=mode_state(session)
    with torch.no_grad():
        x=session.fit_x[:min(128,len(session.fit_x))]
        rng=torch.Generator(device='cpu').manual_seed(session.seed+900+session.step)
        mask,donor=m.corruption_plan(len(x),len(session.fit_x),rng)
        other=m.apply_corruption(x,session.fit_x,mask,donor) if session.arm=='marginal_ssl_frozen' else x
        h=session.net.encode(x).double();a=session.net.project(x).double();b=session.net.project(other).double()
        a=a/a.norm(dim=1,keepdim=True);b=b/b.norm(dim=1,keepdim=True);cos=a@b.T
        diagonal=cos.diagonal();off=(cos.sum()-diagonal.sum())/(len(x)*(len(x)-1))
        result={'embedding_variance':float(h.var(dim=0,unbiased=False).mean()),'positive_cosine':float(diagonal.mean()),
            'offdiagonal_cosine':float(off),'probe_actual_changed_value_fraction':float((x!=other).double().mean()),
            'probe':'first128FIT_separate_seeded_corruption_no_training_RNG_use'}
    require(e.tree_hash(session.snapshot())==before and e.tree_hash(mode_state(session))==e.tree_hash(modes),'SSL diagnostic state/RNG unchanged')
    require(all(math.isfinite(v) for k,v in result.items() if k!='probe'),'Finite SSL diagnostics')
    return result

def decode(ctx,session):
    torch=ctx['torch'];np=ctx['np'];e=ctx['modules']['stage_engine']
    before=e.tree_hash(session.snapshot());modes=mode_state(session)
    for net in nets(session).values():net.eval()
    with torch.no_grad():
        if ctx['intent']['stage']=='ssl':
            embedding=torch.cat([session.net.encode(x[None,:]) for x in session.fit_x]).cpu().numpy()
            projection=torch.cat([session.net.project(x[None,:]) for x in session.fit_x]).cpu().numpy()
            value={'fit_ids':np.asarray(session.fit_ids),'embedding':embedding,'projection':projection}
            statistics=ssl_statistics(ctx,session)
        else:
            fit=torch.cat([session.predict(x[None,:]) for x in session.fit_x]).cpu().numpy()
            query=ctx['packets']['query']['raw_query_x22'].to(ctx['device'])
            predicted=torch.cat([session.predict(x[None,:]) for x in query]).cpu().numpy()
            labels=session.fit_y.detach().cpu().numpy()
            wmape=np.abs(fit-labels).sum(0)/np.abs(labels).sum(0)
            statistics={'FIT_only_WMAPE':wmape.tolist(),'FIT_only_joint_score':float(100*(1-wmape.mean()))}
            value={'fit_ids':np.asarray(session.fit_ids),'FIT_prediction':fit,
                   'query_ids':np.asarray(ctx['packets']['query']['query_ids']),'query_prediction':predicted}
            require(np.isfinite(fit).all() and np.isfinite(predicted).all() and (fit>0).all() and (predicted>0).all(),'Finite positive saved physical predictions')
    restore_modes(session,modes)
    require(e.tree_hash(session.snapshot())==before and e.tree_hash(mode_state(session))==e.tree_hash(modes),'Saved decode leaves optimizer/allRNG/modes/grads unchanged')
    return value,statistics

def save_point(ctx,session,output,trace,ledger):
    torch=ctx['torch'];np=ctx['np'];e=ctx['modules']['stage_engine']
    state=envelope(ctx,session,trace,ledger);state_sha=e.tree_hash(state)
    decode_value,statistics=decode(ctx,session)
    require(e.tree_hash(envelope(ctx,session,trace,ledger))==state_sha,'Saved evaluation state exact')
    stem='step_'+str(session.step).zfill(6);checkpoint=output/(stem+'.pt')
    require(not checkpoint.exists(),'No checkpoint overwrite');torch.save(state,checkpoint)
    decoded=output/(stem+'_FIT_decode.npz');np.savez(decoded,**{k:v for k,v in decode_value.items() if not k.startswith('query')})
    record={'step':session.step,'checkpoint':ref(checkpoint,state_sha),'FIT_decode':ref(decoded)}
    stat_path=output/(stem+'_FIT_statistics.json');write_new(stat_path,statistics);record['statistics']=ref(stat_path)
    if ctx['intent']['stage']=='head':
        pred=output/(stem+'_query_prediction.npz');np.savez(pred,query_ids=decode_value['query_ids'],prediction=decode_value['query_prediction'])
        record['prediction']=dict(ref(pred),ordered_query_ids_sha256=ctx['intent']['scope_binding']['ordered_query_ids_sha256'])
    else:record['prediction']=None
    return record

def execute(ctx):
    torch=ctx['torch'];e=ctx['modules']['stage_engine'];i=ctx['intent'];output=Path(i['output_dir'])
    require(output.is_absolute() and not output.exists() and not output.resolve().is_relative_to(ctx['capsule'].resolve()),'Worker uniquely owns absent output outside capsule')
    output.mkdir(parents=True,exist_ok=False)
    identity=own_identity();write_new(output/'IDENTITY.json',{'schema':'feature_stage_worker_identity_v1','identity':identity,
        'intent_sha256':ctx['intent_sha256'],'intent_file_sha256':ctx['intent_file_sha256'],'study_binding':i['study_binding']})
    counts={'optimizer_steps':0,'backward_calls':0};original_step=torch.optim.AdamW.step;original_backward=torch.Tensor.backward
    def step(opt,*args,**kwargs):
        value=original_step(opt,*args,**kwargs);counts['optimizer_steps']+=1;return value
    def backward(tensor,*args,**kwargs):counts['backward_calls']+=1;return original_backward(tensor,*args,**kwargs)
    torch.optim.AdamW.step=step;torch.Tensor.backward=backward;started=time.perf_counter()
    try:
        state=checkpoint_value(ctx,i['parent_checkpoint']) if i['parent_checkpoint'] else None
        if state is not None:require(state['session']['step']==state['intent']['target_step']==i['start_step'],'Only actual completed terminal resume')
        session=construct(ctx,state)
        require(session.step==i['start_step'] and counts['optimizer_steps']==counts['backward_calls']==0,'No optimizer step during construction/restore')
        trace=copy.deepcopy(state['trace']) if state else []
        prior=i['start_step'];ledger={'cumulative_updates':prior,'cumulative_backward_calls':prior,
            'segment_optimizer_steps':0,'segment_backward_calls':0}
        records=[save_point(ctx,session,output,trace,ledger)]
        points=ctx['freeze'].get('engineering_checkpoint_points',[0,1,2,3]) if ctx['synthetic'] else ([0,6000] if i['stage']=='ssl' else [0,500,2000,6000,12000,20000])
        while session.step<i['target_step']:
            item=session.update();item['head_gradient_norm_after_clip']=grad_norm(ctx,session.head) if i['stage']=='head' else None
            item['encoder_gradient_norm_after_clip']=grad_norm(ctx,session.net.encoder if i['stage']=='ssl' else session.rep.encoder)
            item['projection_gradient_norm_after_clip']=grad_norm(ctx,session.net.projection if i['stage']=='ssl' else session.rep.projection)
            if i['stage']=='ssl' and (session.step%250==0 or session.step==i['target_step']):item.update(ssl_statistics(ctx,session))
            trace.append(item)
            require(session.step-prior==counts['optimizer_steps']==counts['backward_calls'],'Real optimizer/backward hooks agree with stage clock')
            ledger.update(cumulative_updates=session.step,cumulative_backward_calls=session.step,
                segment_optimizer_steps=counts['optimizer_steps'],segment_backward_calls=counts['backward_calls'])
            if session.step in points or session.step==i['target_step']:records.append(save_point(ctx,session,output,trace,ledger))
        result={'schema':'feature_stage_worker_receipt_v1','status':'completed','intent_sha256':ctx['intent_sha256'],
            **{k:copy.deepcopy(i[k]) for k in ('simulation_only','chain_id','scope','arm','stage','seed','study_binding','scope_binding','start_step','parent_checkpoint_sha256','ssl_boundary_checkpoint_sha256')},
            'stage_completed_steps':session.step,'segment_updates':session.step-prior,**counts,
            'terminal_checkpoint':records[-1]['checkpoint'],'prediction':records[-1]['prediction'],'score':None,
            'checkpoint_records':records,'scalar_trace':trace,'identity':identity,'source_hashes':ctx['manifest']['source_hashes'],
            'elapsed_seconds':time.perf_counter()-started,'query_truth_physically_absent':True,'query_metrics_computed':False,
            'FIT_targets_physically_absent':i['stage']=='ssl','query_features_physically_absent':i['stage']=='ssl',
            'synthetic_engineering_only':ctx['synthetic'],'scientific_SSL6000_completed':not ctx['synthetic'] and i['stage']=='ssl' and session.step==6000,
            'max_allocated_cuda_bytes':torch.cuda.max_memory_allocated() if ctx['device'].startswith('cuda') else 0,
            'automatic_retry':False,'optimizer_configuration':e.OPT_CONFIG}
        if not ctx['synthetic']:ctx['modules']['control_schema'].validate_worker_receipt(i,result)
        write_new(output/'RESULT.json',result)
        return result
    except BaseException as error:
        write_new(output/'FAILED.json',{'schema':'feature_stage_failed_execution_v1','status':'invalid_execution_preserved',
            'intent_sha256':ctx['intent_sha256'],'error_type':type(error).__name__,'error':str(error),**counts,'automatic_retry':False})
        raise
    finally:torch.optim.AdamW.step=original_step;torch.Tensor.backward=original_backward

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--intent',required=True);parser.add_argument('--intent-sha',required=True)
    parser.add_argument('--freeze',required=True);parser.add_argument('--freeze-sha',required=True);parser.add_argument('--device',choices=['cpu','cuda:0'],required=True)
    args=parser.parse_args();ctx=validate_context(args.intent,args.intent_sha,args.freeze,args.freeze_sha,args.device)
    execute(packets(runtime(ctx)))

if __name__=='__main__':main()

"""Reuse reviewed R3 ownership/resource/capsule kernels; new gate, no numeric IO."""
import hashlib,json,os,pathlib,sys,time
sys.dont_write_bytecode=True
H=pathlib.Path(__file__).resolve().parent;GRAPH=H.parents[1];R=GRAPH.parents[1]
def load(path,name):
    import importlib.util
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
base=load(GRAPH/'common.py','_inherited_graph_metadata')
sha=base.sha;read=base.read;kernel=base.kernel;profile=base.profile;free=base.free
guard=base.guard;primitives=base.primitives;lookup=base.lookup;native=base.native;native_check=base.native_check
ARMS=('oof_training_anchor','fullfit_function_anchor');STAGES=('selected','refit')
EPOCHS=20;SEED=261002
KEYS=base.CAPSULE_KEYS|{'fit_oof_time','fit_fullfit_time'}
def own(path):
    p=pathlib.Path(path).resolve()
    if not p.is_relative_to(H):raise ValueError('New outputs only new steel3 anchor home')
    return p
def write(path,value,exclusive=False):return base.write(own(path),value,exclusive)
def source_hash():return read(H/'SCIENCE.json')['science_sha256']
def identity(helper):
    me=base.identity(helper);me['source_sha256']=source_hash();return me
def gate(role,inputs=False):
    g=read(H/'ROOT_GATE.json')
    allowed=('ROOT_APPROVED_ANCHOR_REPLAY_ONLY','ROOT_APPROVED_ANCHOR_FIXED20_PAIR')
    ready_path=H/('REPLAY_READY.json' if g.get('status')==allowed[0] else 'READY.json')
    ready=read(ready_path)
    digest=g.get('replay_ready_sha256') if g.get('status')==allowed[0] else g.get('ready_sha256')
    if g.get('status') not in allowed or digest!=sha(ready_path) or not g.get('source_accepted') or ready['science_sha256']!=source_hash():raise ValueError('Separate current ROOT source/actual gate required')
    if role in ('fit','cold','scorer','pair') and g['status']!=allowed[1]:raise ValueError('Replay-only gate does not authorize fit')
    if g.get('query_truth_absent_from_workers') is not True or g.get('native_threads')!=1 or g.get('worker_budget_gib')!=1.4:raise ValueError('Physical query truth and original resource contract')
    if g['status']==allowed[1] and (g.get('fit_calls')!=4 or g.get('epochs')!=20 or g.get('fresh_states')!=4 or g.get('seed')!=SEED or g.get('order_batch_tolerance_min')!=1e-4 or g.get('order_batch_tolerance_ton')!=1e-8):raise ValueError('Explicit finite pair and cold numeric contract')
    for rel,digest in ready['source_hashes'].items():
        if sha(H/rel)!=digest:raise ValueError('Source drift '+rel)
    for path,digest in ready['external_source_hashes'].items():
        if sha(path)!=digest:raise ValueError('Inherited source drift '+path)
    if inputs:
        for path,digest in ready['input_hashes'].items():
            if sha(path)!=digest:raise ValueError('Input/model drift '+path)
    if (H/'STOP').exists() or (GRAPH/'STOP').exists() or (R/'STOP').exists():raise RuntimeError('STOP')
    return ready,g
def stage_boundary(stage):
    meta=read(GRAPH/'CAPSULES'/(stage+'.json'))
    proof=base.stage_contract(meta['stage_boundary'])
    if sha(GRAPH/'CAPSULES'/(stage+'.npz'))!=meta['capsule_sha256']:raise ValueError('Original capsule drift')
    return meta,proof
def verify_reservation(helper,start,token):
    me=identity(helper);deadline=time.monotonic()+5;ledger=R/'runtime/OWNED_START_RESERVATIONS/LEDGER.json'
    while True:
        if ledger.is_file():
            found=[e for e in read(ledger)['entries'] if e.get('state')=='LAUNCHED' and e.get('identity',{}).get('pid')==me['pid']]
            if found:
                if len(found)!=1:raise ValueError('One owned reservation')
                e=found[0]
                if any(e.get('identity',{}).get(k)!=me[k] for k in ('pid','create_time','executable','cmdline')) or e.get('cmdline')!=me['cmdline'] or e.get('token')!=token or e.get('helper_sha256')!=sha(helper) or e.get('source_sha256')!=source_hash() or e.get('budget_gib')!=1.4 or e.get('native_threads')!=1 or e.get('start_path')!=str(start):raise ValueError('Token/PID/create/exe/cmd/helper/science/budget/native/start ledger binding')
                return e
        if time.monotonic()>deadline:raise ValueError('No controller reservation: zero decode/load/fit')
        time.sleep(.05)
def packet(stage):
    r=read(H/'REPLAY'/stage/'REPLAY.json');meta,proof=stage_boundary(stage)
    if r['stage_boundary']!=meta['stage_boundary'] or r['original_capsule_record_sha256']!=sha(GRAPH/'CAPSULES'/(stage+'.json')) or not r['full19_query_replay_exact'] or r['new_fit_calls']!=0:raise ValueError('Stage exact replay receipt')
    for name,digest in r['files'].items():
        if sha(H/'REPLAY'/stage/name)!=digest:raise ValueError('Replay packet drift')
    return r
def persisted(d):
    d=own(d);r=read(d/'PERSISTED.json');packet(r['stage'])
    required={'MODEL.joblib','INITIAL.pt','INPUT.npz','EXPECTED.npy','CURVES.json','SETTINGS.json','TRAJECTORY_MANIFEST.json'}
    if set(r['files'])!=required or r['actual_fit_calls']!=1 or r['epochs']!=EPOCHS or r['selected_epoch']!=EPOCHS or r['source_sha256']!=source_hash():raise ValueError('Fixed terminal20 persisted contract')
    for name,digest in r['files'].items():
        if sha(d/name)!=digest:raise ValueError('Own persisted state drift')
    trajectory=read(d/'TRAJECTORY_MANIFEST.json')
    if [v['epoch'] for v in trajectory['states']]!=list(range(EPOCHS+1)):raise ValueError('All states/predictions saved before cold')
    for row in trajectory['states']:
        for k in ('model','prediction'):
            if sha(d/row[k]['path'])!=row[k]['sha256']:raise ValueError('Trajectory state drift')
    return r

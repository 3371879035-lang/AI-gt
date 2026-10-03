"""One fixed-clock deployment counterfactual. Commands require a reviewed root gate.
Never invoke the old exporter's train/freeze/extract entrypoints. Never write old roots.
"""
from pathlib import Path
import os,sys,json,hashlib,importlib.util,zipfile,csv,io,time,socket
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
OUT=Path(__file__).resolve().parent
KIT=Path(r'D:\AI+钢铁2\research\20261002_until22\user_requested_E235\MODEL_REPRODUCTION')
OLD=KIT.parent.parent
CANDIDATE='IC01_E235ExactGraph_NoSharpness_Fixed11'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
def save(name,value):
    target=(OUT/name).resolve()
    if not target.is_relative_to(OUT.resolve()):raise ValueError('Output escaped release')
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
def mod(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

def verify_sources():
    manifest=read(OUT/'SOURCE_MANIFEST.json')
    for name,digest in manifest['files'].items():
        if sha(OUT/name)!=digest:raise ValueError('Candidate source changed '+name)
    for p,digest in manifest['external_bindings'].items():
        if sha(p)!=digest:raise ValueError('Frozen external binding changed '+p)
    for name,digest in read(KIT/'E235_ARTIFACT_MANIFEST.json').items():
        if sha(KIT/name)!=digest:raise ValueError('E235 artifact changed '+name)
    for name,digest in read(KIT/'PARAMETER_MANIFEST.json').items():
        if sha(KIT/name)!=digest:raise ValueError('Frozen W07 parameter changed '+name)
    return manifest

def root_gate(command):
    repair=read(OUT/'EXPORT_REPAIR_ROOT_GATE.json')
    if command!='cold' or repair.get('actual_fits_authorized')!=0 or repair.get('helper_sha256')!=sha(Path(__file__)) or repair.get('original_helper_sha256')!=sha(OUT/'run_information_candidate.py'):raise ValueError('Exact new zero-fit root export gate required')
    verify_sources();gate=read(OUT/'ROOT_EXECUTION_GATE.json')
    if gate.get('approved') is not True or command not in gate.get('commands',[]):raise ValueError('Root review gate missing')
    if gate.get('source_manifest_sha256')!=sha(OUT/'SOURCE_MANIFEST.json'):raise ValueError('Gate source mismatch')
    import psutil
    available=psutil.virtual_memory().available/2**30
    logical=psutil.cpu_count();used=logical*psutil.cpu_percent(interval=.5)/100
    resource={'time_unix':time.time(),'available_gib':available,'used_cpu_cores':used,'logical_cores':logical,'memory_reserve_gib':5,'estimated_peak_increment_gib':.9,'native_threads':1,'foreign_processes_untouched':True}
    save(command+'_RESOURCE_GATE.json',resource)
    if available<5.9 or logical-used<3:raise RuntimeError('Resource gate: need 5.9 GiB and 3 idle cores before single native thread job')
    proc=psutil.Process(os.getpid())
    save(command+'_START.json',{'pid':os.getpid(),'process_create_time':proc.create_time(),'executable':sys.executable,'argv':sys.argv,'command':command,'source_manifest_sha256':sha(OUT/'SOURCE_MANIFEST.json'),'time_unix':time.time(),'root_gate_sha256':sha(OUT/'ROOT_EXECUTION_GATE.json')})
    return psutil

def scientific():
    import numpy as np,torch
    torch.set_num_threads(1)
    try:torch.set_num_interop_threads(1)
    except RuntimeError:pass
    socket.socket=lambda *args,**kwargs: (_ for _ in ()).throw(RuntimeError('Offline only'))
    sys.path.insert(0,str(OUT));sys.path.append(str(KIT))
    runtime=mod('_ic01_runtime',KIT/'t2/runtime.py')
    helper=mod('_ic01_frozen_serving',KIT/'export_requested_e235.py')
    warm=mod('_ic01_warm',OUT/'warm_sharpness.py')
    return np,torch,runtime,helper,warm

def train():
    if (OUT/'model.joblib').exists() or (OUT/'FULL_REFIT.json').exists() or (OUT/'train_START.json').exists():raise ValueError('Single fit already started/artifact exists; no implicit retry')
    psutil=root_gate('train');np,torch,runtime,helper,warm=scientific()
    frozen=read(KIT/'DEPLOYMENT_FREEZE.json');assert frozen['settings']['epochs']==11 and frozen['seed']==261002
    frame=runtime.read_frame(KIT/'data','train')
    x=frame[runtime.FEATURES].to_numpy(float);y=frame[['tap_iron','tap_time_len']].to_numpy(float)
    with np.load(OLD/'data/dataset.npz',allow_pickle=False) as d:
        assert np.array_equal(x,d['X']) and np.array_equal(y,d['y']) and np.array_equal(frame.sample_id.to_numpy(),d['ids'])
    assert len(x)==2754
    with np.load(KIT/'evidence/full_training_row_excluding_baseline.npz',allow_pickle=False) as d:parent=d['parent'].copy()
    assert parent.shape==(2754,2)
    entries=[]
    for old in read(OLD/'data/warm_experts/dev0/manifest.json')['refit']['entries']:
        cp=KIT/'models'/f'{old["member_id"]}.pt';src=KIT/'source/distribution.py';mp=KIT/'evidence'/f'{old["member_id"]}_FULL_REFIT_ORIGIN.json'
        entries.append({**old,'checkpoint_path':str(cp),'checkpoint_sha256':sha(cp),'source_path':str(src),'source_sha256':sha(src),'metadata_path':str(mp),'metadata_sha256':sha(mp)})
    cfg={**frozen['config'],'sharp_radius':0.,'deployment_only':True,'warm_entries':entries,'fit_idx':list(range(2754)),'query_idx':[0],'training_dataset_sha256':frozen['training_dataset_sha256'],'expected_training_dataset_sha256':frozen['training_dataset_sha256']}
    settings={**frozen['settings'],'sharp_radius':0.}
    mod('_ic01_deployment_scope',OUT/'deployment_scope.py').validate_full_refit(cfg,entries,2754,1)
    checkpoints=[torch.load(e['checkpoint_path'],map_location='cpu',weights_only=True) for e in entries]
    probe=warm.JointExperts({**cfg,'coefficients':[float(e['coefficient']) for e in entries]},runtime.FEATURES,261002,checkpoints,[Path(e['source_path']).read_text('utf-8') for e in entries])
    def statehash(state):
        h=hashlib.sha256()
        for k,v in sorted(state.items()):h.update(k.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.detach().cpu().numpy().tobytes())
        return h.hexdigest()
    # Existing graph buffers are fixed aggregation coefficients and fixed log centers.
    buffers=[{'name':k,'shape':list(v.shape),'sha256':hashlib.sha256(v.cpu().numpy().tobytes()).hexdigest()} for k,v in probe.network.named_buffers()]
    if any(not (r['name']=='coefficients' or r['name'].endswith('.log_center')) for r in buffers):raise ValueError('Unexpected mutable buffer: review required')
    rng=np.random.default_rng(261002);rng.random((2754,13));permutations=hashlib.sha256()
    for _ in range(11):permutations.update(rng.permutation(2754).astype('<i8').tobytes())
    save('TRAIN_BINDINGS.json',{'candidate':CANDIDATE,'settings':settings,'seed':261002,'row_order_sha256':hashlib.sha256(frame.sample_id.to_numpy().astype('U').tobytes()).hexdigest(),'initial_state_sha256':statehash(probe.network.state_dict()),'parameter_graph':[{'name':k,'shape':list(v.shape),'requires_grad':v.requires_grad} for k,v in probe.network.named_parameters()],'buffers':buffers,'permutation_sha256':permutations.hexdigest(),'parent_npz_sha256':sha(KIT/'evidence/full_training_row_excluding_baseline.npz'),'entries':entries,'native_threads':torch.get_num_threads(),'versions':{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__},'optimizer_initial_moments':'empty new AdamW, same as E235','expected_optimizer_updates':11*((2754+127)//128),'gradient_evaluations_per_update':1,'reference_gradient_evaluations_per_update':2,'full_weights_deployment_only':True,'development_evaluation_forbidden':True})
    del probe,checkpoints
    ticks=[]
    def progress():
        if psutil.virtual_memory().available/2**30<5:raise RuntimeError('Available memory below 5 GiB reserve; stop own fit')
        ticks.append(len(ticks)+1);print(json.dumps({'candidate':CANDIDATE,'epoch':len(ticks),'epochs':11}),flush=True)
    result=warm.fit_predict(cfg,x,y,parent,x[:1],parent[:1],runtime.FEATURES,261002,selected_settings=settings,callback=progress)
    assert len(ticks)==11 and result['selected_settings']==settings
    result['model'].save(OUT/'model.joblib')
    restored=warm.JointExperts.load(OUT/'model.joblib')
    assert np.array_equal(restored.predict(x[:5],parent[:5]),result['model'].predict(x[:5],parent[:5]))
    save('FULL_REFIT.json',{'candidate':CANDIDATE,'settings':settings,'curves':result['curves'],'training_rows':2754,'model_sha256':sha(OUT/'model.joblib'),'training_error_not_validation':True,'query_targets_used':False,'official_feedback_used_for_fit':False,'completed_epochs':11,'automatic_submit':False})

def cold():
    root_gate('cold');np,torch,runtime,helper,warm=scientific()
    refit=read(OUT/'FULL_REFIT.json');assert refit['model_sha256']==sha(OUT/'model.joblib') and refit['completed_epochs']==11
    frame=runtime.read_frame(KIT/'data','test');assert len(frame)==322 and frame.sample_id.is_unique
    assert all('R2S2' in str(s) for s in frame.sample_id)
    parent=helper.w07(frame,KIT,runtime)
    model=warm.JointExperts.load(OUT/'model.joblib');prediction=model.predict(frame[runtime.FEATURES].to_numpy(float),parent)
    assert np.isfinite(prediction).all() and (prediction>0).all() and np.array_equal(prediction[:,0],parent[:,0])
    package=OUT/'package';package.mkdir(exist_ok=True);csvpath=package/'result.csv';runtime.write_result(csvpath,frame.sample_id,prediction)
    with zipfile.ZipFile(KIT.parent/'package/求放过_bf_tap_predict_round2.zip') as z:old_csv=z.read('result.csv')
    old=list(csv.reader(io.StringIO(old_csv.decode('utf-8-sig'))));new=list(csv.reader(io.StringIO(csvpath.read_text('utf-8-sig'))))
    assert old[0]==new[0]==['sample_id','pred_tap_iron','pred_tap_time_len'] and len(new)==323
    assert all(a[0]==b[0] and a[1]==b[1] for a,b in zip(old[1:],new[1:]))
    oldiron=np.asarray([float(r[1]) for r in old[1:]],dtype=np.float64)
    newiron=np.asarray([float(r[1]) for r in new[1:]],dtype=np.float64)
    assert np.array_equal(oldiron.view(np.uint64),newiron.view(np.uint64))
    reference_model=warm.JointExperts.load(KIT/'e235_model.joblib')
    reference_prediction=reference_model.predict(frame[runtime.FEATURES].to_numpy(float),parent)
    assert all(a[1]==f'{v[0]:.10f}' and a[2]==f'{v[1]:.10f}' for a,v in zip(old[1:],reference_prediction))
    save('REFERENCE_COLD_VERIFICATION.json',{'all_322_reference_rows_reproduce_archived_E235_at_original_10_decimal_serialization':True,'reference_model_sha256':sha(KIT/'e235_model.joblib'),'reference_csv_sha256':hashlib.sha256(old_csv).hexdigest(),'same_target_free_current_runtime':True,'actual_fits':0,'query_labels_read':0,'Iron_raw_to_10decimal_roundtrip_maxAbs':float(np.max(np.abs(oldiron-prediction[:,0]))),'raw_candidate_Iron_bitwise_equals_parent':True,'exported_candidate_Iron_bits_and_strings_equal_E235':True,'original_v1_failed_only_raw_vs_serialized_bitwise_assertion':True})
    csvdigest=sha(csvpath)
    archived=[]
    for p in [KIT.parent/'package/求放过_bf_tap_predict_round2.zip',OLD/'user_requested_more_candidates/packages/E217_CorrectedPooledControl/求放过_bf_tap_predict_round2.zip',OLD/'user_requested_more_candidates/packages/E215_IndividualExpertSupervision/求放过_bf_tap_predict_round2.zip',OLD.parent.parent/'baseline_96p513/submitted_96p513.zip']:
        with zipfile.ZipFile(p) as z:data=z.read('result.csv')
        if hashlib.sha256(data).hexdigest()==csvdigest:raise ValueError('CSV duplicates archived candidate; spend no slot')
        rows=list(csv.reader(io.StringIO(data.decode('utf-8-sig'))));numbers=np.array([[float(r[1]),float(r[2])] for r in rows[1:]])
        if np.array_equal(numbers,prediction):raise ValueError('Numeric predictions duplicate archive; spend no slot')
        archived.append({'zip':str(p),'zip_sha256':sha(p),'csv_sha256':hashlib.sha256(data).hexdigest()})
    archive=package/'求放过_bf_tap_predict_round2.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        info=zipfile.ZipInfo('result.csv',date_time=(2026,10,3,22,0,0));info.compress_type=zipfile.ZIP_DEFLATED;z.writestr(info,csvpath.read_bytes())
    with zipfile.ZipFile(archive) as z:assert z.namelist()==['result.csv'] and z.testzip() is None and z.read('result.csv')==csvpath.read_bytes()
    save('COLD_VERIFICATION.json',{'candidate':CANDIDATE,'rows':322,'zip_sha256':sha(archive),'csv_sha256':sha(csvpath),'exact_iron_numeric_bits_and_csv_strings_vs_E235':True,'dataset_version':'synthetic_round2_v2','archived_dedup':archived,'dedup_scope':'Known locally archived package set; root must check any additional historical submitted package before manual submission','test_labels_used':False,'automatic_submit':False,'official_score':None,'status':'CREATED_COLD_VERIFIED_MANUAL_REVIEW_REQUIRED'})
    print(json.dumps({'candidate':CANDIDATE,'zip':str(archive),'zip_sha256':sha(archive)}),flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['cold']);args=parser.parse_args()
    {'train':train,'cold':cold}[args.command]()

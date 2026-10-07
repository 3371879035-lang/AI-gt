"""Isolated actual Time-member builder. Never uses historical cache builders."""
import os,sys
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import ctypes,hashlib,importlib.util,json,pathlib,subprocess,time,zipfile
import numpy as np
import torch
torch.set_num_threads(1)
HERE=pathlib.Path(__file__).resolve().parent
STORAGE_BINDING_SHA256='870a6a4aabc325a1f9fa796df6cf2cd779f3344a457bfef059408c4a21b29d4b'
def storage_binding():
    p=HERE/'STORAGE_BINDING.json'
    if hashlib.sha256(p.read_bytes()).hexdigest()!=STORAGE_BINDING_SHA256:raise ValueError('immutable storage binding')
    value=json.loads(p.read_text('utf-8'))
    store=pathlib.Path(value['service_directory']).resolve();data=pathlib.Path(value['data_root']).resolve()
    expected=pathlib.Path(r'D:\AI+钢铁2\research\20261003_causal_reset\service_objective').resolve()
    if store!=expected or pathlib.Path(value['allowed_output_root']).resolve()!=store or data!=store.parent/'data':raise ValueError('storage outside approved own root')
    return store,data
STORE,DATA=storage_binding()
OLD=pathlib.Path(r'D:\AI+钢铁2\research\20261003_until11')
BINDINGS=HERE/'VALIDATED_WORLD_BINDINGS.json'
OFFSETS=(0,100000,200000)

def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(pathlib.Path(p).read_text('utf-8-sig'))
def ih(rows):return hashlib.sha256(np.asarray(rows,dtype='<i8').tobytes()).hexdigest()
def save(p,data):
    p=pathlib.Path(p).resolve()
    storage_binding()
    if STORE not in p.parents:raise ValueError('write outside own root')
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n','utf-8')

def resource_gate():
    class Status(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),('total',ctypes.c_ulonglong),('available',ctypes.c_ulonglong),('page',ctypes.c_ulonglong),('available_page',ctypes.c_ulonglong),('virtual',ctypes.c_ulonglong),('available_virtual',ctypes.c_ulonglong),('extended',ctypes.c_ulonglong)]
    state=Status();state.length=ctypes.sizeof(state)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):raise OSError('memory')
    import psutil
    storage_binding()
    available=state.available/2**30;cores=os.cpu_count()
    cpu_percent=psutil.cpu_percent(interval=.3);used_cores=cpu_percent/100*cores
    if available<5.9 or cores<3 or used_cores>cores-2:raise RuntimeError('DEFERRED_RESOURCE')
    return dict(available_ram_gib=available,logical_cores=cores,cpu_percent=cpu_percent,estimated_used_cpu_cores=used_cores,own_threads=1,reserved_cpu_cores=2)

def stage_binding(stage,fold='dev0'):
    storage_binding()
    worlds=read(BINDINGS)
    candidates=[v[0] for v in worlds.values() if v[0]['stage']==stage and v[0]['fold']==fold]
    if len(candidates)!=1:raise ValueError('stage binding')
    w=candidates[0]
    A=w['teacher_fit_idx'];C=w['correction_calibration_idx']
    with np.load(DATA/'parents_w07'/fold/'predictions.npz',allow_pickle=False) as z:
        current=z['selection_train_idx' if stage=='selection' else 'train_idx'].astype(int).tolist()
        query=z['selection_valid_idx' if stage=='selection' else 'valid_idx'].astype(int).tolist()
    if len(set(A))!=len(A) or len(set(C))!=len(C) or set(A)&set(C) or set(A)|set(C)!=set(current) or set(current)&set(query):raise ValueError('A/C/current/query')
    if ih(current)!=w['current_fit_hash'] or ih(query)!=w['current_query_hash'] or ih(A)!=w['teacher_fit_hash'] or ih(A)!=w['calibration_fit_hash']:raise ValueError('stage row binding')
    return w

def selective_targets(dataset,nrows,allowed):
    """Decode individual allowed rows only; never accesses z['y']."""
    allowed=set(allowed);y=np.full((nrows,2),np.nan)
    with zipfile.ZipFile(dataset) as archive,archive.open('y.npy') as stream:
        version=np.lib.format.read_magic(stream)
        if version==(1,0):shape,fortran,dtype=np.lib.format.read_array_header_1_0(stream)
        elif version==(2,0):shape,fortran,dtype=np.lib.format.read_array_header_2_0(stream)
        else:raise ValueError('target header version')
        if shape!=(nrows,2) or dtype.hasobject:raise ValueError('target shape')
        offset=stream.tell()
        if fortran:
            for column in range(2):
                for row in sorted(allowed):
                    stream.seek(offset+(column*nrows+row)*dtype.itemsize)
                    y[row,column]=np.frombuffer(stream.read(dtype.itemsize),dtype=dtype,count=1)[0]
        else:
            for row in sorted(allowed):
                stream.seek(offset+row*2*dtype.itemsize)
                y[row]=np.frombuffer(stream.read(2*dtype.itemsize),dtype=dtype,count=2)
    forbidden=list(set(range(nrows))-allowed)
    if not np.isnan(y[forbidden]).all() or not np.isfinite(y[list(allowed)]).all():raise ValueError('target scope')
    return y

def module(filename):
    storage_binding()
    binding=read(HERE/'SOURCE_BINDINGS.json')[filename]
    p=HERE/'sources'/filename
    if sha(p)!=binding['sha256']:raise ValueError('primitive copied bytes changed')
    name='_common_teacher_'+filename[:-3]
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m);return m

def replay(checkpoint,source,x,names):
    p=source.validate_recipe(checkpoint['recipe'])
    net=source._model(len(p['input_features']),np.ones((2,2)),[1],p,checkpoint['seed'])
    net.load_state_dict(checkpoint['state_dict']);net.eval()
    a=x[:,[names.index(n) for n in p['input_features']]]
    a=(a-np.asarray(checkpoint['center']))/np.asarray(checkpoint['scale'])
    with torch.no_grad():out=net(torch.tensor(a,dtype=torch.float32)).numpy()
    if out.ndim==3:out=out[:,:,1]
    return out[:,0].astype(float)

def build_member(w,ordinal,branch,x,y,names,output):
    gate=resource_gate();start=time.monotonic()
    if branch not in (1,2):raise ValueError('new branches1/2 only')
    A=w['teacher_fit_idx'];C=w['correction_calibration_idx'];entry=w['entries'][ordinal]
    member=entry['member'];seed=member['seed']+OFFSETS[branch]
    if not np.isnan(y[C]).all() or not np.isnan(y[list(set(range(len(y)))-set(A))]).all():raise ValueError('builder A-only labels')
    original=torch.load(entry['path'],map_location='cpu',weights_only=True)
    if sha(entry['path'])!=entry['sha256']:raise ValueError('original checkpoint')
    recipe=original['recipe'];cols=[names.index(n) for n in recipe['input_features']]
    ax=x[A][:,cols];probe=x[A[:4]][:,cols]
    if 'rebuilt_job' not in member:
        filename='canonical_distribution.py';source=module(filename)
        p=source.validate_recipe(recipe);epochs=int(original['selected_epochs'])
        infer,detail=source._stage(ax,y[A],[1],p,seed,epochs=epochs)
        closure=dict(zip(infer.__code__.co_freevars,[v.cell_contents for v in infer.__closure__]))
        ck=dict(recipe=p,seed=seed,cols=[1],center=ax.mean(0).tolist(),scale=np.where(ax.std(0)>1e-8,ax.std(0),1.).tolist(),
                state_dict={k:v.detach().cpu().clone() for k,v in closure['model'].state_dict().items()},selected_epochs=epochs)
        before=infer(probe)[:,0].astype(float);inner_train=A;inner_stop=[];fits=1
    else:
        filename='pool_distribution.py';source=module(filename)
        pred,detail=source.fit_predict(recipe,x[A],y[A],x[A[:4]],seed=seed,feature_names=names)
        ck=source.EXPORTED_CHECKPOINT
        before=pred[:,1];epochs=int(detail['selected_epochs']);fits=2
        inner_train=np.asarray(A)[detail['inner_train_indices']].tolist()
        inner_stop=np.asarray(A)[detail['inner_stop_indices']].tolist()
    if ck['seed']!=seed or ck['recipe']!=source.validate_recipe(recipe):raise ValueError('seed/recipe')
    if not np.allclose(ck['center'],ax.mean(0),rtol=1e-10,atol=1e-8) or not np.allclose(ck['scale'],np.where(ax.std(0)>1e-8,ax.std(0),1.),rtol=1e-10,atol=1e-8):raise ValueError('A-only preprocessing')
    output=pathlib.Path(output).resolve()
    storage_binding()
    if STORE not in output.parents:raise ValueError('output outside own')
    output.mkdir(parents=True,exist_ok=True);path=output/'weights.pt';torch.save(ck,path)
    same=replay(torch.load(path,map_location='cpu',weights_only=True),source,x[A[:4]],names)
    if not np.allclose(before,same,rtol=0,atol=1e-5):raise ValueError('saved graph replay')
    np.save(output/'probe_X.npy',x[A[:4]])
    save(output/'names.json',names)
    proc=subprocess.run([sys.executable,'-X','utf8','-B',str(HERE/'teacher_adapter.py'),'--cold',str(path),filename,str(output/'probe_X.npy'),str(output/'names.json'),str(output/'cold.npy')],cwd=HERE,capture_output=True,text=True)
    if proc.returncode:raise RuntimeError(proc.stderr)
    cold=np.load(output/'cold.npy')
    if not np.array_equal(cold,same):raise ValueError('fresh cold mismatch')
    final_gate=resource_gate()
    report=dict(status='ACTUAL_PRIMITIVE_ENGINEERING_PASS_NOT_GAIN',stage=w['stage'],fold=w['fold'],ordinal=ordinal,branch=branch,
        original_seed=member['seed'],actual_seed=seed,seed_offset=OFFSETS[branch],recipe=recipe,selected_epochs=epochs,primitive_fit_count=fits,
        A_rows=len(A),C_rows=len(C),fit_idx=A,inner_train_idx=inner_train,inner_stop_idx=inner_stop,
        teacher_fit_hash=ih(A),teacher_hold_hash=ih(C),preprocessing_A_only=True,target_rows_decoded=A,
        C_and_query_targets_NaN=True,evaluation_labels_used=False,query_features_used_for_fit=False,
        source_path=str(HERE/'sources'/filename),source_sha256=sha(HERE/'sources'/filename),checkpoint_path=str(path),checkpoint_sha256=sha(path),
        saved_replay_max_abs=float(abs(before-same).max()),fresh_replay_bitwise=True,seconds=time.monotonic()-start,resource_gate=gate,final_resource_gate=final_gate)
    save(output/'MEMBER_REPORT.json',report);return report

def benchmark():
    gate=resource_gate();save(STORE/'BENCHMARK_RESOURCE_GATE.json',gate)
    dataset=DATA/'dataset.npz'
    with np.load(dataset,allow_pickle=False) as z:x=z['X'].astype(float);names=z['names'].tolist()
    w=stage_binding('selection');y=selective_targets(dataset,len(x),w['teacher_fit_idx'])
    reports=[]
    for ordinal in (0,6):
        report=build_member(w,ordinal,1,x,y,names,STORE/'benchmark'/str(ordinal));reports.append(report)
        print(json.dumps({k:report[k] for k in ('ordinal','actual_seed','selected_epochs','seconds','status')}),flush=True)
    save(STORE/'BENCHMARK_REPORT.json',dict(status='TWO_ACTUAL_PRIMITIVES_PASS_PENDING_ROOT_REVIEW',members=reports,full76_started=False,
        dependencies=['Python standard library','numpy','torch','threadpoolctl'],fixed_seed_offsets=list(OFFSETS),fixed_canonical_epochs='original checkpoint selected_epochs',pool_budget='original recipe epochs/min_epochs/patience/eval_every',dataset_sha256=sha(dataset),bindings_sha256=sha(BINDINGS)))

def build_all(stages=('selection','refit')):
    if not stages or any(s not in ('selection','refit') for s in stages):raise ValueError('Unknown teacher stage')
    review=read(STORE/'ROOT_TEACHER_BUILD_REVIEW.json')
    if review['status']!='APPROVED_FIXED76_SAME_A_TEACHERS':raise ValueError('root teacher construction review')
    for name,digest in review['source_files'].items():
        if sha(HERE/name)!=digest:raise ValueError('root-reviewed source changed '+name)
    if review.get('storage_binding_sha256')!=STORAGE_BINDING_SHA256:raise ValueError('root storage binding hash')
    for item in read(HERE/'INPUT_BINDINGS.json')['files']:
        if sha(item['path'])!=item['sha256']:raise ValueError('root-bound construction input changed')
    resource_gate()
    dataset=DATA/'dataset.npz'
    with np.load(dataset,allow_pickle=False) as z:x=z['X'].astype(float);names=z['names'].tolist()
    summary=[]
    for stage in stages:
        w=stage_binding(stage);y=selective_targets(dataset,len(x),w['teacher_fit_idx'])
        branches=[]
        for branch in range(3):
            members=[]
            for ordinal,entry in enumerate(w['entries']):
                if branch==0:
                    if sha(entry['path'])!=entry['sha256'] or sha(entry['source'])!=entry['source_sha256']:raise ValueError('reuse branch0 source/weights')
                    record=dict(ordinal=ordinal,actual_seed=entry['member']['seed'],checkpoint_path=entry['path'],checkpoint_sha256=entry['sha256'],source_path=entry['source'],source_sha256=entry['source_sha256'])
                else:
                    output=STORE/'teachers'/'dev0'/stage/str(branch)/str(ordinal)
                    prior=STORE/'benchmark'/str(ordinal)/'MEMBER_REPORT.json'
                    report_path=output/'MEMBER_REPORT.json'
                    if report_path.is_file():report=read(report_path)
                    elif stage=='selection' and branch==1 and ordinal in (0,6) and prior.is_file():report=read(prior)
                    else:report=build_member(w,ordinal,branch,x,y,names,output)
                    if report['teacher_fit_hash']!=ih(w['teacher_fit_idx']) or report['actual_seed']!=entry['member']['seed']+OFFSETS[branch] or report['ordinal']!=ordinal or report['branch']!=branch or report['stage']!=stage:raise ValueError('cached own member scope')
                    original=torch.load(entry['path'],map_location='cpu',weights_only=True)
                    if report['fit_idx']!=w['teacher_fit_idx'] or report['target_rows_decoded']!=w['teacher_fit_idx'] or not report['C_and_query_targets_NaN'] or report['evaluation_labels_used']:raise ValueError('cached label boundary')
                    if report['recipe']!=original['recipe'] or report['selected_epochs']<0:raise ValueError('cached own recipe/epochs')
                    if 'rebuilt_job' in entry['member']:
                        if report['selected_epochs']>report['recipe']['epochs']:raise ValueError('cached pool epoch budget')
                    elif report['selected_epochs']!=original['selected_epochs']:raise ValueError('cached archived epoch budget')
                    if set(report['inner_train_idx'])|set(report['inner_stop_idx'])!=set(w['teacher_fit_idx']) or set(report['inner_train_idx'])&set(report['inner_stop_idx']):raise ValueError('cached fit traces')
                    for p,h in [('checkpoint_path','checkpoint_sha256'),('source_path','source_sha256')]:
                        if sha(report[p])!=report[h]:raise ValueError('own member artifacts')
                    record={k:report[k] for k in ('ordinal','actual_seed','checkpoint_path','checkpoint_sha256','source_path','source_sha256')}
                    record['engineering_report_path']=str(report_path if report_path.is_file() else prior)
                    summary.append(dict(stage=stage,branch=branch,ordinal=ordinal,seconds=report['seconds'],selected_epochs=report['selected_epochs']))
                members.append(record)
            branches.append(dict(branch=branch,members=members))
        manifest=dict(status='COMPLETE_SAME_A_THREE_TIME_BRANCHES',fold='dev0',stage=stage,teacher_fit_hash=ih(w['teacher_fit_idx']),teacher_hold_hash=ih(w['correction_calibration_idx']),
            A=w['teacher_fit_idx'],C=w['correction_calibration_idx'],branches=branches,shared_fixed_baseline=True,shared_shift=True,independent_complete_baseline_groups=False,
            root_review_sha256=sha(STORE/'ROOT_TEACHER_BUILD_REVIEW.json'))
        save(STORE/'teachers'/'dev0'/stage/'STAGE_MANIFEST.json',manifest)
        save(STORE/('TEACHER_BUILD_PROGRESS_'+stage+'.json'),dict(status='TEACHER_CONSTRUCTION_ONLY_NOT_FORMAL_TRAINING',completed=len(summary),members=summary))
    suffix='' if len(stages)==2 else '_'+stages[0]
    save(STORE/('TEACHER_BUILD_REPORT'+suffix+'.json'),dict(status='TEACHER_STAGES_CONSTRUCTED_PENDING_ACTUAL_GRAPH_ENGINEERING',stages=list(stages),new_members=len(summary),members=summary,benefit_established=False))

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--cold':
        _,_,path,filename,xpath,npath,dest=sys.argv
        if STORE not in pathlib.Path(dest).resolve().parents:raise ValueError('cold output outside store')
        np.save(dest,replay(torch.load(path,map_location='cpu',weights_only=True),module(filename),np.load(xpath),read(npath)))
    elif len(sys.argv)>1 and sys.argv[1]=='--build-all':build_all()
    elif len(sys.argv)>2 and sys.argv[1]=='--build-stage':build_all((sys.argv[2],))
    else:benchmark()

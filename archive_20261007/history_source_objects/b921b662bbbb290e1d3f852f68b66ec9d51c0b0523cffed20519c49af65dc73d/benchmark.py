"""ONE root-gated actual57/first64-X benchmark; explicit synthetic probes only.

No official target NPZ members are accessed. No fitting/learning/live wiring.
Reviewed analytical/thread source stays frozen. All output is caller-private.
"""
import ctypes, hashlib, json, os, pathlib, sys, threading, time, traceback
sys.dont_write_bytecode=True
HERE=pathlib.Path(__file__).resolve().parent
ANALYTIC=HERE.parent;CPU=ANALYTIC.parent;STORE=CPU.parent;ROOT=STORE.parent
SNAP=STORE/'actual_snapshot/6d3bb8d1fc6824af065704c29dbf24e185f154ea7a78e70cfc510683515d24ce'
ROOT_GATE=ROOT/'reviews/ANALYTIC_HEAD_SOURCE_ROOT_REVIEW.json'
GIB=1024**3

def available():
    class M(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','available','pt','pa','vt','va','ex')]
    m=M();m.length=ctypes.sizeof(m)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):raise OSError('RAM query')
    return m.available
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as stream:
        for part in iter(lambda:stream.read(1024**2),b''):h.update(part)
    return h.hexdigest()
def read(path):return json.loads(pathlib.Path(path).read_text('utf-8-sig'))
def save(name,value):
    path=(HERE/name).resolve()
    if path.parent!=HERE:raise ValueError('benchmark output outside own actual_benchmark')
    temporary=path.with_suffix(path.suffix+'.partial')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf8');os.replace(temporary,path)

def run(preimport):
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','PYTHONDONTWRITEBYTECODE'):os.environ[k]='1'
    gate=read(ROOT_GATE)
    if gate['status']!='ROOT_SOURCE_SYNTHETIC_APPROVED_FOR_BOUNDED_ACTUAL_X_ONLY_BENCHMARK':raise ValueError('root actual analytical scope gate')
    if gate['numerical_gate']['backward_relative_L2']!=1e-5 or gate['numerical_gate']['tensor_scaled_absolute_eps_multiplier']!=16:raise ValueError('preset numerical gate drift')
    for n,digest in gate['source_files'].items():
        if sha(ANALYTIC/n)!=digest:raise ValueError('reviewed analytic source changed '+n)
    for item in read(ANALYTIC/'DEPENDENCY_HASHES.json'):
        if sha(item['Path'])!=item['Hash'].lower():raise ValueError('golden/source dependency changed '+item['Path'])
    original=read(STORE/'D1_ACTUAL_WORKER_ROOT_REVIEW.json')
    if original['status']!='APPROVED_ACTUAL_FIXED_D1_DEV0_INTERNAL_ONLY' or pathlib.Path(original['snapshot_path']).resolve()!=SNAP:raise ValueError('immutable legal loader gate')
    for n,digest in original['source_files'].items():
        if sha(SNAP/n)!=digest:raise ValueError('immutable loader source changed '+n)
    dataset=ROOT/'data/dataset.npz';partition=ROOT/'data/parents_w07/dev0/predictions.npz'
    if sha(dataset)!=original['dataset_sha256'] or sha(partition)!=original['parent_prediction_sha256']:raise ValueError('legal X/partition hash drift')
    import numpy as np
    import psutil
    import torch
    sys.path.insert(0,str(CPU));sys.path.insert(0,str(ANALYTIC));sys.path.insert(0,str(SNAP))
    from actual_loader import load_bound_stage,storage
    from source_factory_parallel import INVENTORY,tensor_hash
    from implicit_transfer import streamed_head_adjoint_vjp
    from analytic_geometry import AnalyticGeometry
    from thread_geometry import ThreadGeometry
    import parallel_geometry as resource
    torch.set_num_threads(1);torch.set_num_interop_threads(1);storage()
    process=psutil.Process();identity=dict(pid=process.pid,create_time=process.create_time(),exe=process.exe(),cmdline=process.cmdline(),benchmark_sha256=sha(__file__),root_review_sha256=sha(ROOT_GATE))
    save('PROCESS_IDENTITY.json',identity)
    report=dict(status='RUNNING_ACTUAL_X_ONLY_SYNTHETIC_PROBES',scope='actual57_first64_selection_fit_X_only',targets_decoded=False,teacher_fits=False,BODY_updated=False,official_label_learning=False,scoring=False,live_D1_changed=False,scientific_benefit_established=False,process=identity,preset_relative_l2=1e-5,preset_tensor_eps_multiplier=16,source_files=gate['source_files'],dataset_sha256=original['dataset_sha256'],partition_sha256=original['parent_prediction_sha256'],phases={})
    stats=dict(preimport_available_bytes=preimport,min_available_bytes=available(),max_working_bytes=0,max_private_bytes=0,max_sampled_own_core_equivalents=0.,reserve_violation=False)
    stop=threading.Event();phase={'name':'load_legal_X_and_teachers'}
    def monitor():
        previous=process.cpu_times();tick=time.monotonic()
        while not stop.is_set():
            free=available();m=resource.process_memory();cpu=process.cpu_times();now=time.monotonic()
            cores=max(0.,cpu.user-previous.user+cpu.system-previous.system)/max(1e-9,now-tick)
            previous=cpu;tick=now
            stats['min_available_bytes']=min(stats['min_available_bytes'],free);stats['max_working_bytes']=max(stats['max_working_bytes'],m['working_set_bytes']);stats['max_private_bytes']=max(stats['max_private_bytes'],m['private_bytes']);stats['max_sampled_own_core_equivalents']=max(stats['max_sampled_own_core_equivalents'],cores)
            if free<5*GIB:stats['reserve_violation']=True
            save('LIVE.json',dict(status='RUNNING',phase=phase['name'],own_core_equivalents=cores,own_percent_all_logical=cores/(os.cpu_count() or 1)*100,**stats));stop.wait(1)
    sampler=threading.Thread(target=monitor,daemon=True);sampler.start()
    def guard():
        if stats['reserve_violation'] or available()<5*GIB:raise RuntimeError('DEFER: actual analytical benchmark RAM reserve')
    def measured(label,fn):
        phase['name']=label;guard();before=process.cpu_times();tick=time.perf_counter();result=fn();wall=time.perf_counter()-tick;after=process.cpu_times();guard()
        cpu=after.user-before.user+after.system-before.system
        report['phases'][label]=dict(wall_seconds=wall,own_cpu_seconds=cpu,mean_own_core_equivalents=cpu/max(wall,1e-9),mean_own_percent_all_logical=cpu/max(wall,1e-9)/(os.cpu_count() or 1)*100)
        save('PARTIAL_REPORT.json',report);return result
    def forward_compare(gold,value):
        return dict(anchor_bitwise=bool(torch.equal(gold[0],value[0])),raw96_bitwise=bool(torch.equal(gold[1],value[1])),anchor_max_abs=float((gold[0]-value[0]).abs().max()),raw96_max_abs=float((gold[1]-value[1]).abs().max()),finite=bool(all(torch.isfinite(t).all() for t in [*gold,*value])))
    def gradient_compare(gold,value):
        numerator=sum((gold[n].double()-value[n].double()).square().sum() for n in gold);denominator=sum(t.double().square().sum() for t in gold.values())
        zero=bool(denominator==0)
        relative=0. if zero and bool(numerator==0) else (None if zero else float(torch.sqrt(numerator/denominator)))
        tensors=[]
        for n in gold:
            g=gold[n];v=value[n];difference=float((g-v).abs().max());scale=max(1.,float(g.abs().max()));limit=16*torch.finfo(g.dtype).eps*scale
            tensors.append(dict(name=n,dtype=str(g.dtype),max_abs=difference,golden_max_abs=float(g.abs().max()),limit=limit,pass_absolute=difference<=limit))
        finite=all(bool(torch.isfinite(t).all()) for t in [*gold.values(),*value.values()])
        result=dict(bitwise=all(torch.equal(gold[n],value[n]) for n in gold),golden_norm=float(torch.sqrt(denominator)),difference_norm=float(torch.sqrt(numerator)),golden_zero_norm=zero,relative_l2=relative,max_abs=max(t['max_abs'] for t in tensors),finite=finite,all_tensor_absolute_pass=all(t['pass_absolute'] for t in tensors),relative_l2_pass=(bool(numerator==0) if zero else relative<=1e-5),worst_tensor=tensors[max(range(len(tensors)),key=lambda i:tensors[i]['max_abs'])])
        result['pass']=finite and result['all_tensor_absolute_pass'] and result['relative_l2_pass']
        return result,tensors
    def certify(items):
        for c in items:
            if not c['converged'] or c['stationarity_linf']>1e-10 or c['adjoint_residual_linf']>1e-10 or c['min_hessian_eigenvalue']<.002*.999999:raise ValueError('unchanged smooth HEAD/adjoint certificate failed')
    try:
        # Access X/names and index arrays only; never requests y or predictions.
        with np.load(dataset,allow_pickle=False) as z:X=z['X'].astype(float);names=z['names'].tolist()
        with np.load(partition,allow_pickle=False) as z:fit=z['selection_train_idx'].astype(int);query=z['selection_valid_idx'].astype(int)
        if len(fit)<64 or len(set(fit))!=len(fit) or set(fit)&set(query):raise ValueError('legal first64 fit-X scope')
        stage=load_bound_stage(dict(arm='joint',fit_idx=fit.tolist(),query_idx=query.tolist()),X[fit],X[query],names)
        theta=stage.theta0;fixture=torch.tensor(X[fit[:64]],dtype=torch.float64);theta_hash=tensor_hash(theta)
        model_hashes=[tensor_hash({**dict(m.named_parameters()),**dict(m.named_buffers())}) for world in stage.view.experts for m in world]
        recipes=[[ck['recipe'] for ck in w.checkpoints] for w in stage.worlds];inverse={digest:sid for sid,(_,digest) in INVENTORY.items() if sid!='synthetic_dynamic_fixture'};ids=[]
        for w in stage.worlds:
            branch=[]
            for o,(entry,ck,source) in enumerate(zip(w.binding['entries'],w.checkpoints,w.sources)):
                if entry['source_sha256'] not in inverse or entry['member']['index']!=o or ck['seed']!=entry['member']['seed'] or hashlib.sha256(source.encode()).hexdigest()!=entry['serialized_source_sha256']:raise ValueError('57-member source/recipe/seed binding')
                branch.append(inverse[entry['source_sha256']])
            ids.append(branch)
        save('LOCAL_BINDINGS.json',dict(fit_first64_indices=fit[:64].tolist(),names=names,theta0_sha256=theta_hash,teacher_artifacts=stage.view.provenance['actual_artifacts'],source_ids=ids))
        analytic=measured('analytic_architecture_source_validation',lambda:AnalyticGeometry(stage.view,recipes,ids,str(SNAP/'differentiable_world_view.py')))
        def components(fn):
            anchors=[];raw=[]
            with torch.no_grad():
                for start in range(0,64,16):guard();a,r=fn(theta,fixture[start:start+16]);anchors.append(a);raw.append(r)
            return torch.cat(anchors),torch.cat(raw)
        golden=measured('golden_forward64',lambda:components(stage.view.components))
        serial=measured('serial_analytic_forward64',lambda:components(analytic.components));report['forward']={'serial_analytic':forward_compare(golden,serial)}
        if not all(report['forward']['serial_analytic'][n] for n in ('anchor_bitwise','raw96_bitwise','finite')):raise ValueError('preset actual forward bitwise gate failed')
        # Feature-only raw RMS and explicit constant100; no official target mean.
        rms=golden[1].square().mean(0).sqrt();rms=torch.where(rms>1e-12,rms,torch.ones_like(rms))
        stage.view.normalization=dict(rms=rms.detach().clone(),mean_time=100.)
        row=torch.arange(64,dtype=torch.float64);wa=torch.sin(row*.17)/64;wd=torch.cos(row[:,None]*.11+torch.arange(96,dtype=torch.float64)[None,:]*.07)/64
        def vjp(fn):
            value={n:torch.zeros_like(t) for n,t in theta.items()}
            for start in range(0,64,16):
                guard();g=fn(theta,fixture[start:start+16],wa[start:start+16],wd[start:start+16])
                for n in value:value[n]=value[n]+g[n]
            return value
        gg=measured('golden_arbitrary_VJP64',lambda:vjp(stage.view.geometry_vjp));ag=measured('serial_analytic_arbitrary_VJP64',lambda:vjp(analytic.geometry_vjp))
        report['arbitrary_VJP']={};comparison,details=gradient_compare(gg,ag);report['arbitrary_VJP']['serial_analytic']=comparison;save('VJP_serial_analytic_tensor_metrics.json',details)
        if not comparison['pass']:raise ValueError('preset actual arbitrary VJP gate failed serial analytic')
        # The only probe targets are a recorded teacher-derived synthetic formula.
        probe=golden[0].mean(1)+torch.sin(row)
        halves=[dict(X=fixture[:32],time=probe[:32]),dict(X=fixture[32:],time=probe[32:])]
        split=dict(view=lambda t,z:stage.view.physical_anchor_and_head_design(t,z,stage.view.normalization),scale=100.,halves=halves)
        gp=measured('golden_synthetic_full_stopped_implicit64',lambda:streamed_head_adjoint_vjp(theta,split,geometry_vjp=stage.view.geometry_vjp,chunk=16));certify(gp['certificates'])
        ap=measured('serial_analytic_synthetic_full_stopped_implicit64',lambda:streamed_head_adjoint_vjp(theta,{**split,'view':analytic.view_geometry},geometry_vjp=analytic.geometry_vjp,chunk=16));certify(ap['certificates'])
        report['implicit']={}
        def adjoint_compare(label,candidate):
            entry={}
            for key in ('gradient','stopped_gradient'):
                comparison,details=gradient_compare(gp[key],candidate[key]);entry[key]=comparison;save('IMPLICIT_'+label+'_'+key+'_tensor_metrics.json',details)
                if not comparison['pass']:report['implicit'][label]=entry;raise ValueError('preset actual implicit gate failed '+label+' '+key)
            entry['certificates_exact']=gp['certificates']==candidate['certificates'];entry['smooth_transfer_exact']=gp['smooth_transfer']==candidate['smooth_transfer'];entry['certificates']=candidate['certificates']
            if not entry['certificates_exact'] or not entry['smooth_transfer_exact']:raise ValueError('same HEAD objective/certificate values changed')
            report['implicit'][label]=entry
        adjoint_compare('serial_analytic',ap)
        report['thread_runtime']={}
        for requested,label in ((4,'thread4'),(8,'thread8'),(None,'thread_auto')):
            with ThreadGeometry(analytic,workers=requested) as pool:
                forward=measured(label+'_forward64',lambda:components(pool.components));report['forward'][label]=forward_compare(golden,forward)
                if not all(report['forward'][label][n] for n in ('anchor_bitwise','raw96_bitwise','finite')):raise ValueError('preset actual forward bitwise gate failed '+label)
                gradient=measured(label+'_arbitrary_VJP64',lambda:vjp(pool.geometry_vjp));comparison,details=gradient_compare(gg,gradient);report['arbitrary_VJP'][label]=comparison;save('VJP_'+label+'_tensor_metrics.json',details)
                if not comparison['pass']:raise ValueError('preset actual arbitrary VJP gate failed '+label)
                candidate=measured(label+'_synthetic_full_stopped_implicit64',lambda:streamed_head_adjoint_vjp(theta,{**split,'view':pool.view_geometry},geometry_vjp=pool.geometry_vjp,chunk=16));certify(candidate['certificates']);adjoint_compare(label,candidate)
                status=pool.status();report['thread_runtime'][label]=status
                if not status['all_member_states_restored'] or status['intraop_threads']!=1:raise ValueError('actual thread state/native-thread gate')
        guard();stage.teacher_hash_backstop()
        if tensor_hash(theta)!=theta_hash or [tensor_hash({**dict(m.named_parameters()),**dict(m.named_buffers())}) for world in stage.view.experts for m in world]!=model_hashes:raise ValueError('actual BODY/original model state changed')
        for n,digest in gate['source_files'].items():
            if sha(ANALYTIC/n)!=digest:raise ValueError('reviewed source drift during benchmark')
        report.update(status='ACTUAL64_X_ONLY_ANALYTIC_PARITY_PASS_PENDING_ROOT_REVIEW',synthetic_probe_formula='original physical anchor mean + sin(local row index)',synthetic_scale_and_mean_time=100.,RMS_scope='first64 features only frozen original raw geometry',rows=64,chunk=16,members=57,directions_per_member=32,model_states_unchanged=True,theta_unchanged=True,resources=dict(stats),torch_version=torch.__version__,root_review_sha256=sha(ROOT_GATE),threads_drained=True)
        np.savez(HERE/'LOCAL_SYNTHETIC_PROBES.npz',X=fixture.numpy(),probe_targets=probe.numpy(),anchor=golden[0].numpy(),raw=golden[1].numpy(),anchor_cotangent=wa.numpy(),design_cotangent=wd.numpy())
        save('ACTUAL_REPORT.json',report)
        public={k:v for k,v in report.items() if k not in ('process','source_files','thread_runtime')};public['thread_summary']={n:dict(max_workers=s['workers'],observed_threads=s['observed_thread_ids'],admitted_per_round=[x['admitted'] for x in s['admission_history']],all_states_restored=s['all_member_states_restored']) for n,s in report['thread_runtime'].items()}
        save('PUBLIC_REPORT.json',public);print(json.dumps({k:public[k] for k in ('status','forward','arbitrary_VJP','thread_summary','resources')},indent=2),flush=True)
    except Exception as exc:
        report.update(status='INVALID_OR_DEFER_ACTUAL_ANALYTIC_ENGINEERING_NO_SCIENTIFIC_NEGATIVE',error=str(exc),traceback=traceback.format_exc(),resources=dict(stats));save('ACTUAL_REPORT.json',report);save('PUBLIC_REPORT.json',{k:v for k,v in report.items() if k not in ('process','source_files','traceback')});raise
    finally:stop.set();sampler.join(timeout=2)

if __name__=='__main__':
    free=available()
    if free<5.9*GIB:
        report=dict(status='DEFER_PREIMPORT_RAM_NO_BENCHMARK',available_bytes=free,required_GiB=5.9,waiting=False,models_loaded=False,targets_decoded=False);save('ACTUAL_REPORT.json',report);save('PUBLIC_REPORT.json',report);print(json.dumps(report))
    else:run(free)

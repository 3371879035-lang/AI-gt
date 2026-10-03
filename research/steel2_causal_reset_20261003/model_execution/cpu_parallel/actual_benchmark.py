"""Root-authorized first64 selection-fit-X raw geometry benchmark only.

Never accesses dataset target members, learns, refits, scores, or mutates live
snapshots. A single preimport admission either starts this short benchmark or
writes DEFER and exits, without waiting for external jobs.
"""
import ctypes, hashlib, json, os, pathlib, sys, threading, time, traceback
sys.dont_write_bytecode=True
HERE=pathlib.Path(__file__).resolve().parent
ROOT=HERE.parent.parent
SNAP=HERE.parent/'actual_snapshot/6d3bb8d1fc6824af065704c29dbf24e185f154ea7a78e70cfc510683515d24ce'
VIEW_SHA='7515ce6114b2161cc2d068d764ce07fe4a58fe11db0002cadf17b8d2d203083b'
EXPECTED_ADAPTER='0ae37e2a68fec812328ae51e60453d7be83d362cdc1644af35a3bfdc030fead9'
EXPECTED_GEOMETRY='f0110b87f74015354586658fc7c6a9f9e0e19ec7968a674148760b33f298a5a9'
GIB=1024**3
PARENT_BUDGET=900*1024**2
CHILD_BUDGET=640*1024**2
PREIMPORT_REQUIRED=5*GIB+PARENT_BUDGET+2*CHILD_BUDGET

def available():
    class M(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','available','pt','pa','vt','va','ex')]
    m=M();m.length=ctypes.sizeof(m)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):raise OSError('RAM query')
    return m.available

def sha(path):return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(pathlib.Path(path).read_text('utf-8-sig'))
def save(name,value):
    path=(HERE/name).resolve()
    if path.parent!=HERE:raise ValueError('benchmark output outside owned cpu_parallel')
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf8')

def run(preimport_free):
    for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','PYTHONDONTWRITEBYTECODE'):os.environ[n]='1'
    if sha(HERE/'source_factory_parallel.py')!=EXPECTED_ADAPTER or sha(HERE/'parallel_geometry.py')!=EXPECTED_GEOMETRY:raise ValueError('root-reviewed adapter source changed')
    original_gate=read(HERE.parent/'D1_ACTUAL_WORKER_ROOT_REVIEW.json')
    if original_gate['status']!='APPROVED_ACTUAL_FIXED_D1_DEV0_INTERNAL_ONLY' or pathlib.Path(original_gate['snapshot_path']).resolve()!=SNAP:raise ValueError('immutable actual source gate')
    for n,digest in original_gate['source_files'].items():
        if sha(SNAP/n)!=digest:raise ValueError('immutable actual dependency changed')
    if sha(ROOT/'data/dataset.npz')!=original_gate['dataset_sha256'] or sha(ROOT/'data/parents_w07/dev0/predictions.npz')!=original_gate['parent_prediction_sha256']:raise ValueError('owned X/partition hash changed')
    import numpy as np
    import torch
    sys.path.insert(0,str(SNAP))
    from actual_loader import load_bound_stage,storage
    from source_factory_parallel import SourceParallelGeometry,make_descriptors,INVENTORY,tensor_hash
    import parallel_geometry as pg
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    storage()
    stats=dict(preimport_available_bytes=preimport_free,min_available_bytes=available(),max_parent_private_bytes=0,max_parent_working_bytes=0,resource_violation=False)
    stop=threading.Event();phase={'name':'load_bound_X_only'}
    def sample():
        while not stop.is_set():
            free=available();memory=pg.process_memory()
            stats['min_available_bytes']=min(stats['min_available_bytes'],free)
            stats['max_parent_private_bytes']=max(stats['max_parent_private_bytes'],memory['private_bytes'])
            stats['max_parent_working_bytes']=max(stats['max_parent_working_bytes'],memory['working_set_bytes'])
            if free<5*GIB or max(memory['private_bytes'],memory['working_set_bytes'])>PARENT_BUDGET:stats['resource_violation']=True
            save('actual_benchmark_live.json',dict(status='RUNNING_X_ONLY_GEOMETRY',phase=phase['name'],**stats))
            stop.wait(1)
    monitor=threading.Thread(target=sample,daemon=True);monitor.start()
    try:
        # NPZ accesses are explicit and feature/index-only. Target/prediction
        # members are never requested or decompressed.
        with np.load(ROOT/'data/dataset.npz',allow_pickle=False) as z:X=z['X'].astype(float);names=z['names'].tolist()
        with np.load(ROOT/'data/parents_w07/dev0/predictions.npz',allow_pickle=False) as z:
            fit=z['selection_train_idx'].astype(int);query=z['selection_valid_idx'].astype(int)
        if len(fit)<64 or len(set(fit))!=len(fit) or set(fit)&set(query):raise ValueError('selection fit-X scope')
        stage=load_bound_stage(dict(arm='joint',fit_idx=fit.tolist(),query_idx=query.tolist()),X[fit],X[query],names)
        if stage.view.normalization is not None:raise ValueError('raw geometry must not fit normalization')
        recipes=[[ck['recipe'] for ck in w.checkpoints] for w in stage.worlds]
        seeds=[[ck['seed'] for ck in w.checkpoints] for w in stage.worlds]
        inverse={digest:sid for sid,(_,digest) in INVENTORY.items() if sid!='synthetic_dynamic_fixture'}
        source_ids=[]
        for b,w in enumerate(stage.worlds):
            ids=[]
            for o,(entry,ck,source) in enumerate(zip(w.binding['entries'],w.checkpoints,w.sources)):
                if entry['source_sha256'] not in inverse:raise ValueError('actual teacher source outside reviewed factory inventory')
                if ck['seed']!=entry['member']['seed'] or ck['recipe']!=recipes[b][o] or entry['member']['index']!=o:raise ValueError('actual recipe/seed/member binding')
                if hashlib.sha256(source.encode()).hexdigest()!=entry['serialized_source_sha256']:raise ValueError('actual serialized source binding')
                ids.append(inverse[entry['source_sha256']])
            source_ids.append(ids)
        descriptors=make_descriptors(stage.view,recipes,seeds,names,source_ids)
        import pickle
        serialized_sizes=[len(pickle.dumps(descriptors[w::2],protocol=pickle.HIGHEST_PROTOCOL)) for w in range(2)]
        local=dict(fit_first64_indices=fit[:64].tolist(),names=names,teacher_artifacts=stage.view.provenance['actual_artifacts'],descriptor_sha256=[d['descriptor_sha256'] for d in descriptors],source_ids=source_ids,serialized_resident_descriptor_bytes=serialized_sizes,theta0_sha256=tensor_hash(stage.theta0))
        save('actual_benchmark_local_metadata.json',local)
        fixture=torch.tensor(X[fit[:64]],dtype=torch.float64)
        def guard():
            if stats['resource_violation'] or available()<5*GIB:raise RuntimeError('DEFER: benchmark resource reserve/profile exceeded')
        def round_components(geometry):
            anchors=[];responses=[]
            with torch.no_grad():
                for start in range(0,64,16):
                    guard();a,r=geometry(stage.theta0,fixture[start:start+16]);anchors.append(a);responses.append(r)
            return torch.cat(anchors),torch.cat(responses)
        def compare(left,right):return dict(bitwise_equal=bool(torch.equal(left,right)),max_abs_difference=float((left-right).abs().max()),finite=bool(torch.isfinite(left).all() and torch.isfinite(right).all()))
        phase['name']='serial_warmup64';serial_warm=round_components(stage.view.components)
        phase['name']='serial_timed64';start=time.perf_counter();serial=round_components(stage.view.components);serial_seconds=time.perf_counter()-start
        if not all(torch.equal(a,b) for a,b in zip(serial_warm,serial)):raise ValueError('serial raw geometry nondeterminism')
        guard()
        # Admission covers two children in addition to already-resident parent.
        if available()<5*GIB+2*CHILD_BUDGET:raise RuntimeError('DEFER: RAM no longer admits two resident children')
        phase['name']='parallel_cold64';start=time.perf_counter()
        with SourceParallelGeometry(stage.view,descriptors,str(SNAP/'differentiable_world_view.py'),VIEW_SHA,workers=2) as pool:
            if pool.workers!=2:raise RuntimeError('DEFER: two-worker actual benchmark was not admitted')
            cold=round_components(pool.components);cold_seconds=time.perf_counter()-start
            cold_status=pool.status()
            phase['name']='parallel_warm_timed64';start=time.perf_counter();warm=round_components(pool.components);warm_seconds=time.perf_counter()-start
            warm_status=pool.status();guard()
            comparisons=dict(anchor=compare(serial[0],warm[0]),raw96=compare(serial[1],warm[1]),cold_anchor=compare(serial[0],cold[0]),cold_raw96=compare(serial[1],cold[1]))
            if not all(v['bitwise_equal'] and v['finite'] for v in comparisons.values()):raise ValueError('actual raw geometry parity failure')
            if set(pool.worker_threads)!={1}:raise ValueError('child thread contract')
            if [(s['reconstructions'],s['revision_updates']) for s in cold_status]!=[(s['reconstructions'],s['revision_updates']) for s in warm_status]:raise ValueError('warm member cache unexpectedly changed')
            np.savez(HERE/'actual_benchmark_local_arrays.npz',X=fixture.numpy(),serial_anchor=serial[0].numpy(),serial_raw=serial[1].numpy(),parallel_anchor=warm[0].numpy(),parallel_raw=warm[1].numpy())
        phase['name']='children_drained';stage.teacher_hash_backstop();guard()
        report=dict(status='ACTUAL64_X_ONLY_PARALLEL_GEOMETRY_PASS_NO_LEARNING',rows=64,chunk=16,members=57,head_directions_per_member=32,children=2,threads_per_child=1,
                    targets_decoded=False,teacher_fits=False,BODY_updated=False,normalization_fitted=False,scoring=False,scientific_benefit_established=False,
                    comparison=comparisons,serial_warm64_seconds=serial_seconds,parallel_cold64_seconds=cold_seconds,parallel_warm64_seconds=warm_seconds,warm_geometry_speed_ratio=serial_seconds/warm_seconds,
                    resources=dict(stats),parent_reservation_bytes=PARENT_BUDGET,child_reservation_bytes=CHILD_BUDGET,minimum_reserve_bytes=5*GIB,child_status=cold_status,warm_child_status=warm_status,
                    serialized_resident_descriptor_bytes=serialized_sizes,adapter_sha256=EXPECTED_ADAPTER,geometry_sha256=EXPECTED_GEOMETRY,immutable_view_sha256=VIEW_SHA,benchmark_sha256=sha(__file__),source_snapshot=SNAP.name)
        save('actual_benchmark_report.json',report)
        # Compact public report excludes row indices, coefficient values,
        # feature names, model tensors, and original checkpoint metadata.
        public={k:v for k,v in report.items() if k not in ('child_status','warm_child_status')}
        save('actual_benchmark_public.json',public);print(json.dumps(public,indent=2),flush=True)
    finally:stop.set();monitor.join(timeout=2)

if __name__=='__main__':
    free=available()
    if free<PREIMPORT_REQUIRED:
        report=dict(status='DEFER_PREIMPORT_RAM_NO_BENCHMARK',available_bytes=free,required_bytes=PREIMPORT_REQUIRED,parent_reservation_bytes=PARENT_BUDGET,child_reservation_bytes=CHILD_BUDGET,children=2,reserve_bytes=5*GIB,targets_decoded=False,models_loaded=False,waiting=False)
        save('actual_benchmark_report.json',report);save('actual_benchmark_public.json',report);print(json.dumps(report,indent=2))
    else:
        try:run(free)
        except Exception as exc:
            report=dict(status='DEFER_OR_INVALID_PARALLEL_ENGINEERING_NO_SCIENTIFIC_NEGATIVE',error=str(exc),traceback=traceback.format_exc(),targets_decoded=False,teacher_fits=False,scoring=False,scientific_benefit_established=False)
            save('actual_benchmark_report.json',report);save('actual_benchmark_public.json',{k:v for k,v in report.items() if k!='traceback'});print(json.dumps({k:v for k,v in report.items() if k!='traceback'},indent=2));sys.exit(1)

"""Explicit ROOT gate only. One 0-fit dev0 descriptive diagnostic; no default run.

NumPy imported only after admitted START. No torch/checkpoints/fit APIs. Source
and input hashes are checked before work and before declaring completion.
"""
import os,sys
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import ctypes,hashlib,importlib.util,json,pathlib,time,traceback,zipfile
H=pathlib.Path(__file__).resolve().parent; D=H.parent; R=D.parents[1]
SOURCE_FILES=('source.py','MODEL_DIAGNOSTIC_DECISION.json','REASONING_AND_HISTORY.md',
              'actual_caller/run.py','actual_caller/io_boundary.py','actual_caller/test_generated_io.py',
              'actual_caller/GENERATED_IO_REPORT.json','actual_caller/SOURCE_INPUT_BINDINGS.json')
INPUT_FILES=('data/dataset.npz','data/protocol.json','data/parents_w07/dev0/predictions.npz',
             'data/parents_w07/dev0/metadata.json','reviews/LATENT_POOL_PARENT_ROOT_BOUNDARY_AUDIT.json',
             'reviews/LATENT_POOL_ASTRA_ROOT_REVIEW.json')


def sha(path):
    h=hashlib.sha256()
    with pathlib.Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()


def save(path,value):
    path=pathlib.Path(path).resolve()
    if not path.is_relative_to(H):raise ValueError('Own output directory only')
    temp=path.with_suffix(path.suffix+'.partial')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(temp,path)


def read(path):return json.loads(pathlib.Path(path).read_text(encoding='utf-8-sig'))


def free():
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','avail','page','availpage','virt','availvirt','extended')]
    s=S();s.length=ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):raise OSError('RAM query')
    return s.avail/2**30


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m;spec.loader.exec_module(m);return m


def gate():
    p=H/'ROOT_GATE.json'
    if not p.exists():raise ValueError('No ROOT_GATE; actual numeric execution prohibited')
    g=read(p)
    if g.get('status')!='ROOT_APPROVED_ONE_ZERO_FIT_PARENT_WORLD_DIAGNOSTIC' or g.get('root_source_accepted') is not True:
        raise ValueError('Root gate scientific source acceptance required')
    if g.get('grouping')!='literal_raw_spout_no' or g.get('fold')!='dev0' or g.get('new_fits')!=0:
        raise ValueError('Frozen descriptive scope')
    if set(g.get('source_files',{}))!=set(SOURCE_FILES) or set(g.get('input_bindings',{}))!=set(INPUT_FILES):
        raise ValueError('Exact mandatory source/input/root-audit bindings required')
    for rel,digest in g['source_files'].items():
        if sha(D/rel)!=digest:raise ValueError('Diagnostic/caller source drift '+rel)
    for rel,digest in g['input_bindings'].items():
        if sha(R/rel)!=digest:raise ValueError('Reviewed input/root-audit drift '+rel)
    proposal=read(H/'SOURCE_INPUT_BINDINGS.json')
    if proposal['input_bindings']!=g['input_bindings'] or proposal['diagnostic_source_sha256']!=sha(D/'source.py'):
        raise ValueError('Frozen proposal input/diagnostic bindings mismatch')
    if g.get('helper_sha256')!=sha(__file__) or g.get('diagnostic_source_sha256')!=sha(D/'source.py'):
        raise ValueError('Explicit helper/diagnostic hashes required')
    audit=read(R/'reviews/LATENT_POOL_PARENT_ROOT_BOUNDARY_AUDIT.json')
    if audit.get('status')!='ROOT_METADATA_BOUNDARY_VERIFIED' or audit.get('failed'):
        raise ValueError('Root parent boundary audit did not pass')
    if audit.get('metadata_sha256')!=sha(R/'data/parents_w07/dev0/metadata.json'):
        raise ValueError('Root audit metadata binding mismatch')
    return g


class Resources:
    def __init__(self,psutil):self.psutil=psutil;self.samples=[];self.native=[]
    def check(self,admission=False):
        gib=free();cores=self.psutil.cpu_count(logical=True)
        if not cores:raise RuntimeError('CPU count unavailable')
        used=self.psutil.cpu_percent(interval=.15)*cores/100
        sample=dict(time_utc=time.time(),free_gib=gib,total_cpu_used_cores=used,
                    sampled_window_seconds=.15,reserve_own_core=1,logical_cores=cores)
        self.samples.append(sample)
        if gib<(5.9 if admission else 5.):raise MemoryError('Admission/runtime RAM reserve')
        if used+1>20:raise RuntimeError('Sampled whole-machine CPUcap20 conservative admission/runtime stop')
        if (H/'STOP').exists() or (R/'STOP').exists():raise RuntimeError('Explicit STOP')
    def native_check(self):
        from threadpoolctl import threadpool_info
        current=threadpool_info();self.native.append(current)
        if not current or any(v.get('num_threads')!=1 for v in current):raise RuntimeError('Measured native thread count must exist and equal1')
    def report(self):
        return dict(samples=self.samples,native_library_measurements=self.native,
                    cpu_policy='Sampled whole-machine occupancy plus one owned core <=20 at each guard; stop on excess, no foreign process action; no continuous hardcap certificate',
                    ram_policy='Admission5.9GiB/runtime5GiB',native_environment=1)


def actual():
    g=gate()
    # psutil is lightweight identity/resource metadata only, no numerical arrays.
    import psutil
    guard=Resources(psutil)
    process=psutil.Process();identity=dict(pid=process.pid,create_time=process.create_time(),
                                         executable=process.exe(),cmdline=process.cmdline())
    try:guard.check(admission=True)
    except BaseException as error:
        save(H/('ADMISSION_FAILURE_'+str(time.time_ns())+'.json'),dict(status='DEFERRED_BEFORE_NUMERIC',
             identity=identity,error_type=type(error).__name__,error_message=str(error),resources=guard.report(),
             numerical_imports_attempted=False,official_label_decodes=0,new_fits=0,checkpoint_loads=0,
             root_gate_sha256=sha(H/'ROOT_GATE.json')))
        raise
    receipt=dict(status='ONE_ZERO_FIT_DIAGNOSTIC_START',identity=identity,root_gate_sha256=sha(H/'ROOT_GATE.json'),
                 helper_sha256=sha(__file__),source_sha256=sha(D/'source.py'),
                 numerical_imports_attempted=False,resources=guard.report(),new_fits=0)
    # Exclusive receipt prevents automatic retries/overwriting previous evidence.
    with (H/'START.json').open('x',encoding='utf-8') as stream:json.dump(receipt,stream,indent=2)
    phase='numpy_import';started=time.monotonic()
    try:
        import numpy as np
        guard.native_check();guard.check()
        diagnostic=load(D/'source.py','_reviewed_parent_world_diagnostic')
        boundary=load(H/'io_boundary.py','_parent_world_io_boundary')
        phase='cached_partitions_and_parent_predictions'
        # Only index arrays and three legal world parents are accessed.
        with np.load(R/'data/parents_w07/dev0/predictions.npz',allow_pickle=False) as z:
            indices={k:z[k].copy() for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')}
            parents={k:z[k].copy() for k in ('selection_train_oof','selection_valid_pred','train_oof')}
        guard.check();metadata=read(R/'data/parents_w07/dev0/metadata.json');protocol=read(R/'data/protocol.json')
        if metadata['prediction_sha256']!=g['input_bindings']['data/parents_w07/dev0/predictions.npz'] or metadata['parent_recipe_hash']!=g['parent_recipe_hash']:
            raise ValueError('Parent input/recipe binding')
        if protocol['dataset_sha256']!=g['input_bindings']['data/dataset.npz']:
            raise ValueError('Dataset protocol binding')
        a,b,tr,va=boundary.checked_partitions(np,indices,int(protocol['rows']))
        worlds,top_binding=boundary.build_worlds(np,diagnostic,indices,parents,metadata)
        phase='raw_currentfit_X_grouping'
        with np.load(R/'data/dataset.npz',allow_pickle=False) as z:
            names=z['names'].tolist()
            if len(names)!=22 or len(set(names))!=22 or names.count('spout_no')!=1:raise ValueError('Exact22 raw field schema')
            raw=z['X']
            if raw.ndim!=2 or raw.shape!=(int(protocol['rows']),22):raise ValueError('X shape')
            category=raw[tr,names.index('spout_no')].copy()
        del raw
        if not np.isfinite(category).all():raise ValueError('Literal spout_no category must be finite; no learned imputation')
        groups={row:float(value).hex() for row,value in zip(tr,category)}
        guard.check();phase='selective_TR_target_decode'
        with zipfile.ZipFile(R/'data/dataset.npz') as archive:
            if archive.namelist().count('y.npy')!=1:raise ValueError('Unique y.npy entry')
            with archive.open('y.npy') as stream:
                y,decode=boundary.selective_targets(np,stream,int(protocol['rows']),tr,guard.check)
        if not np.isnan(y[va]).all():raise ValueError('Outer target boundary')
        private=H/'PRIVATE';private.mkdir(exist_ok=True)
        save(private/'INPUT_BINDING.json',dict(root_gate_sha256=sha(H/'ROOT_GATE.json'),
             input_bindings=g['input_bindings'],source_files=g['source_files'],ordered_indices={k:v.tolist() for k,v in indices.items()},
             top_parent_blocks=top_binding,selective_decode=decode,
             grouping='literal raw spout_no numeric category encoded by float.hex; no bins/search/imputation'))
        save(H/'DECODE_RECEIPT.json',dict(status='TR_ONLY_TARGET_DECODE_COMPLETED',decoded_rows=len(tr),
             decoded_target_values=2*len(tr),outer_rows_left_NaN=len(va),outer_target_values_decoded=0,
             fortran_order=decode['fortran_order'],dtype=decode['dtype'],new_fits=0))
        guard.check();phase='descriptive_diagnostic'
        report=diagnostic.diagnose(a_ids=a,b_ids=b,tr_ids=tr,y_a={i:float(y[i,1]) for i in a},
             y_b={i:float(y[i,1]) for i in b},y_tr={i:float(y[i,1]) for i in tr},
             selection_train_oof=worlds[0],selection_valid_full_a=worlds[1],train_oof=worlds[2],
             feature_groups=groups,grouping_declaration='Root predeclared literal raw currentfit spout_no category; float.hex serialization; no learned bins/group search')
        # Persist completed aggregate immediately, before final resource/hash checks.
        save(H/'AGGREGATE_REPORT.json',report);phase='final_binding_and_resources'
        guard.check();guard.native_check();gate()
        save(H/'COMPLETE.json',dict(status='COMPLETE_ZERO_FIT_DESCRIPTIVE_LOCAL_ONLY',identity=identity,
             root_gate_sha256=sha(H/'ROOT_GATE.json'),aggregate_report_sha256=sha(H/'AGGREGATE_REPORT.json'),
             private_binding_sha256=sha(private/'INPUT_BINDING.json'),resources=guard.report(),
             elapsed_seconds=time.monotonic()-started,official_label_rows_decoded=len(tr),
             outer_labels_decoded=0,checkpoint_loads=0,new_fits=0,official_scores_used=False,
             causal_cause_established=False,aggregate_contains_raw_rows_targets_predictions=False))
    except BaseException as error:
        save(H/'ERROR.json',dict(status='FAILED_OR_RESOURCE_DEFERRED_EVIDENCE_PRESERVED_NO_RETRY',phase=phase,
             error_type=type(error).__name__,error_message=str(error),identity=identity,
             traceback=traceback.format_exc(),resources=guard.report(),
             aggregate_already_persisted=(H/'AGGREGATE_REPORT.json').exists(),new_fits=0,checkpoint_loads=0,
             target_decode_completed=(H/'DECODE_RECEIPT.json').exists(),unknown_missing_evidence_not_invented=True))
        raise


if __name__=='__main__':
    if sys.argv[1:]!=['--actual']:raise ValueError('Explicit root-gated --actual only; no default launch')
    actual()

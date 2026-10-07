"""Zero-fit target-free row-order forensic; SOURCE ONLY until exact root gate."""
import os,sys
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import pathlib,json,hashlib,ctypes,importlib.util,argparse,subprocess,traceback,time,gc
HERE=pathlib.Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SOURCE=ROOT/'model_dream/after_corruption_diagnostic_feedback'
OLD=SOURCE/'frozen_unstarted_transitions_engineering_8addbbd965b2/PRIVATE/transitions'
OUT=HERE/'ACTUAL'
GATE=ROOT/'reviews/FUNCTION_TRAIN_ROWORDER_FORENSIC_ROOT_GATE.json'
TAGS=('selected','refit','learned')
LAST_CPU_SAMPLE=0.0
LAST_BUSY=None
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(pathlib.Path(p).read_text('utf-8-sig'))
def exclusive(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
def ram():
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(k,ctypes.c_ulonglong) for k in ('total','avail','page','availpage','virt','availvirt','extended')]
    s=S();s.length=ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):raise OSError('RAM')
    return s.avail/2**30
def identity(psutil):
    p=psutil.Process()
    return dict(pid=p.pid,create_time_unix=p.create_time(),executable=p.exe(),command=p.cmdline(),sys_argv=list(sys.argv),native_threads=1)
def hashes():
    result={}
    for rel in read(HERE/'SOURCE_MANIFEST.json')['bound_sha256']:
        p=ROOT/rel
        if not p.resolve().is_relative_to(ROOT.resolve()):raise ValueError('Manifest path escape')
        result[rel]=sha(p)
    return result
def bind():
    if (ROOT/'STOP').exists() or (HERE/'STOP').exists():raise RuntimeError('Owned STOP')
    g=read(GATE)
    if g.get('status')!='ROOT_APPROVED_ONE_ZERO_FIT_ROWORDER_FORENSIC' or g.get('actual_fits_authorized')!=0 or g.get('labels_authorized')!=0 or g.get('root_read_entire_helper_and_protocol') is not True:raise ValueError('New explicit root gate required')
    for key,name in [('helper_sha256','run.py'),('protocol_sha256','PROTOCOL.json'),('manifest_sha256','SOURCE_MANIFEST.json'),('AST_report_sha256','AST_REPORT.json')]:
        if g.get(key)!=sha(HERE/name):raise ValueError('Exact frozen gate '+name)
    expected=read(HERE/'SOURCE_MANIFEST.json')['bound_sha256']
    if hashes()!=expected:raise ValueError('Evidence/source bytes drift')
    return expected
def admit():
    bind();available=ram()
    if available<5.9:raise MemoryError('Preimport5.9GiB')
    import psutil
    cores=psutil.cpu_count(logical=True);busy=cores*psutil.cpu_percent(interval=.5)/100
    if cores!=22 or busy>20:raise RuntimeError('Admission requires22 cores and measured totalbusy<=20')
    return psutil,dict(preimport_gib=available,logical_cores=cores,observed_busy_cores=busy,core_cap=20,reserved_cores=2,native_threads=1)
def numeric_modules():
    # Unchanged scientific main performs its own preimport gate BEFORE numerical imports.
    spec=importlib.util.spec_from_file_location('_roworder_unchanged_main',SOURCE/'main.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    import numpy as np,torch
    torch.set_num_threads(1)
    return m,np,torch
def reserve(psutil):
    global LAST_CPU_SAMPLE,LAST_BUSY
    if (ROOT/'STOP').exists() or (HERE/'STOP').exists():raise RuntimeError('Owned STOP')
    available=ram()
    if available<5:raise MemoryError('Runtime5GiB')
    if time.monotonic()-LAST_CPU_SAMPLE>=15:
        LAST_BUSY=psutil.cpu_count(logical=True)*psutil.cpu_percent(interval=.1)/100;LAST_CPU_SAMPLE=time.monotonic()
        if LAST_BUSY>20:raise RuntimeError('Observed busy cap20 exceeded')
    return dict(available_gib=available,observed_busy_cores=LAST_BUSY,cpu_sample_monotonic=LAST_CPU_SAMPLE)
def difference(np,value,reference):
    if value.shape!=reference.shape:raise ValueError('Comparison shape')
    if not np.isfinite(value).all() or not np.isfinite(reference).all() or (reference<=0).any():raise ValueError('Finite positive reference comparison')
    result={}
    for j,target in enumerate(('Iron_t','Time_min')):
        a=value[:,j];b=reference[:,j];absolute=np.abs(a-b)
        # Served reference is strictly positive; division needs no arbitrary epsilon.
        relative=absolute/np.abs(b)
        result[target]=dict(maxAbs=float(absolute.max()),maxRel=float(relative.max()),array_equal=bool(np.array_equal(a,b)),bitwise_equal=bool(a.dtype==b.dtype and a.tobytes()==b.tobytes()),different_rows=int(np.count_nonzero(a!=b)),value_dtype=str(a.dtype),reference_dtype=str(b.dtype),relative_denominator='abs(reference); verified strictly positive')
    return result
def bundle(m,np,tag):
    with np.load(OLD/(tag+'_COLD_INPUT.npz'),allow_pickle=False) as z:
        if set(z.files)!={'X','parent'}:raise ValueError('Exact target-free X,parent only')
        x=z['X'].copy();parent=z['parent'].copy()
    expected=np.load(OLD/(tag+'_EXPECTED.npy'),allow_pickle=False)
    if expected.shape!=(len(x),2) or not len(x) or not np.isfinite(expected).all() or (expected<=0).any():raise ValueError('Positive finite expected')
    model=m.Model.load(OLD/(tag+'_model.pt'))
    return model,x,parent,expected
def predict(psutil,model,x,parent):reserve(psutil);return model.predict(x,parent)
def cold(tag):
    before=bind();psutil,admission=admit()
    exclusive(OUT/(tag+'_COLD_START.json'),dict(identity=identity(psutil),admission=admission,actual_fits=0,labels_read=0))
    try:
        m,np,torch=numeric_modules();model,x,parent,expected=bundle(m,np,tag)
        value=predict(psutil,model,x,parent)
        with (OUT/(tag+'_FRESH.npy')).open('xb') as f:np.save(f,value,allow_pickle=False)
        exclusive(OUT/(tag+'_COLD_REPORT.json'),dict(identity=identity(psutil),comparison=difference(np,value,expected),prediction_sha256=sha(OUT/(tag+'_FRESH.npy')),actual_fits=0,labels_read=0,resource=reserve(psutil)))
    finally:
        after=hashes();exclusive(OUT/(tag+'_COLD_ORIGINAL_HASHES.json'),dict(before=before,after=after,all_equal=before==after))
        if before!=after:raise ValueError('Original source/evidence mutation')
def launch():
    before=bind();psutil,admission=admit()
    exclusive(OUT/'START.json',dict(identity=identity(psutil),admission=admission,actual_fits=0,labels_read=0))
    try:
        m,np,torch=numeric_modules();reports={}
        for tag in TAGS:
            model,x,parent,expected=bundle(m,np,tag)
            state_before=m.digest(model.net);prep_before=json.dumps(model.prep.state(),sort_keys=True)
            q=model.prep.transform(x)
            dtypes=dict(X=str(x.dtype),parent=str(parent.dtype),expected=str(expected.dtype),prep_transformed=str(q.dtype),network={k:str(v.dtype) for k,v in model.net.state_dict().items()},torch_default=str(torch.get_default_dtype()))
            comparisons={}
            same=predict(psutil,model,x,parent);comparisons['saved_input_same_order_vs_expected']=difference(np,same,expected)
            reverse=predict(psutil,model,x[::-1],parent[::-1])[::-1];comparisons['reversed_restored_vs_expected']=difference(np,reverse,expected)
            comparisons['reversed_restored_vs_same_order']=difference(np,reverse,same)
            # Actual singletons for every row, never manual row output editing.
            for size in (1,7,32,128,256):
                values=[]
                for start in range(0,len(x),size):values.append(predict(psutil,model,x[start:start+size],parent[start:start+size]))
                batched=np.concatenate(values)
                comparisons['batch_'+str(size)+'_vs_expected']=difference(np,batched,expected)
                comparisons['batch_'+str(size)+'_vs_same_order']=difference(np,batched,same)
                with (OUT/(tag+'_BATCH_'+str(size)+'.npy')).open('xb') as f:np.save(f,batched,allow_pickle=False)
            with (OUT/(tag+'_REVERSED_RESTORED.npy')).open('xb') as f:np.save(f,reverse,allow_pickle=False)
            prep_reverse=model.prep.transform(x[::-1])[::-1]
            row=dict(comparisons=comparisons,actual_dtypes=dtypes,prep_reversed_restored_array_equal=bool(np.array_equal(q,prep_reverse)),net_state_before=state_before,net_state_after=m.digest(model.net),prep_state_unchanged=prep_before==json.dumps(model.prep.state(),sort_keys=True),rows=len(x),actual_fits=0,labels_read=0,tolerance_defined=False,repair_PASS_claimed=False)
            if row['net_state_before']!=row['net_state_after'] or not row['prep_state_unchanged']:raise ValueError('Frozen fit state mutated')
            exclusive(OUT/(tag+'_ROWORDER_REPORT.json'),row);reports[tag]=row
            del model,x,parent,expected,q,same,reverse,prep_reverse,values,batched;gc.collect()
        # Three sequential fresh processes; they never compute labels or fit.
        fresh={}
        for tag in TAGS:
            reserve(psutil)
            if ram()<5.9:raise MemoryError('Cold preimport5.9GiB')
            command=[sys.executable,'-X','utf8','-B',str(pathlib.Path(__file__).resolve()),'--actual','--cold',tag]
            with (OUT/(tag+'_COLD.log')).open('x',encoding='utf-8') as log:
                p=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                child_process=psutil.Process(p.pid)
                exclusive(OUT/(tag+'_COLD_PROCESS.json'),dict(pid=p.pid,create_time_unix=child_process.create_time(),executable=child_process.exe(),observed_command=child_process.cmdline(),requested_command=command,parent_identity=identity(psutil),child_identity_receipt=tag+'_COLD_START.json'))
                code=p.wait()
            exclusive(OUT/(tag+'_COLD_EXIT.json'),dict(returncode=code,actual_fits=0,labels_read=0))
            if code:raise RuntimeError('Cold child failed; preserve partial; no retry')
            fresh[tag]=read(OUT/(tag+'_COLD_REPORT.json'))
        bind();exclusive(OUT/'REPORT.json',dict(status='FORENSIC_MEASUREMENTS_COMPLETE_PENDING_ROOT_INTERPRETATION',reports=reports,fresh=fresh,actual_fits=0,labels_read=0,outer_scored=False,tolerance_defined=False,repair_PASS_claimed=False,benefit_established=False,candidate=False,resource=reserve(psutil)))
    finally:
        after=hashes();exclusive(OUT/'ORIGINAL_HASHES_BEFORE_AFTER.json',dict(before=before,after=after,all_equal=before==after))
        if before!=after:raise ValueError('Original source/evidence mutation')
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--actual',action='store_true');parser.add_argument('--cold',choices=TAGS);args=parser.parse_args()
    if not args.actual:raise SystemExit('SOURCE ONLY: independent exact root gate and --actual required')
    try:cold(args.cold) if args.cold else launch()
    except Exception as e:
        exclusive(OUT/((args.cold+'_COLD_ERROR.json') if args.cold else 'ERROR.json'),dict(status='FAIL_CLOSED_PARTIAL_PRESERVED_NO_RETRY',error=str(e),traceback=traceback.format_exc(),actual_fits=0,labels_read=0));raise

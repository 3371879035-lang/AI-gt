"""Zero-fit selected cold evidence recovery; requires new exact root gate."""
import os,sys
sys.dont_write_bytecode=True
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_k]='1'
import pathlib,json,hashlib,ctypes,subprocess,importlib.util,traceback,argparse,datetime
HERE=pathlib.Path(__file__).resolve().parent
SOURCE=HERE.parent
ROOT=SOURCE.parents[1]
OLD=SOURCE/'actual_engineering/PRIVATE/diagonal'
GATE=ROOT/'reviews/FUNCTION_TRAIN_COLD_RECOVERY_ROOT_GATE.json'
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(pathlib.Path(p).read_text('utf-8'))
def exclusive(p,v):
    with pathlib.Path(p).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def ram():
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(k,ctypes.c_ulonglong) for k in ('total','avail','page','availpage','virt','availvirt','extended')]
    s=S();s.length=ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):raise OSError('RAM')
    return s.avail/2**30

def identity():
    k=ctypes.windll.kernel32;k.GetCommandLineW.restype=ctypes.c_wchar_p;k.GetCurrentProcess.restype=ctypes.c_void_p
    times=[ctypes.c_ulonglong() for _ in range(4)]
    if not k.GetProcessTimes(ctypes.c_void_p(k.GetCurrentProcess()),*[ctypes.byref(t) for t in times]):raise OSError('GetProcessTimes')
    return dict(pid=os.getpid(),create_time_unix=times[0].value/1e7-11644473600,create_time_filetime_100ns=times[0].value,executable=sys.executable,command_line=k.GetCommandLineW(),sys_argv=list(sys.argv),native_threads=1)
def bind():
    if (ROOT/'STOP').exists() or (HERE/'STOP').exists():raise RuntimeError('Owned STOP')
    g=read(GATE)
    if g.get('status')!='ROOT_APPROVED_ONE_ZERO_FIT_SELECTED_COLD_RECOVERY' or g.get('actual_fits_authorized')!=0 or g.get('helper_sha256')!=sha(__file__) or g.get('protocol_sha256')!=sha(HERE/'PROTOCOL.json') or g.get('evidence_manifest_sha256')!=sha(HERE/'EVIDENCE_MANIFEST.json'):raise ValueError('Exact new root gate required')
    manifest=read(HERE/'EVIDENCE_MANIFEST.json')
    for rel,h in manifest['evidence_sha256'].items():
        p=ROOT/rel
        if not p.resolve().is_relative_to(ROOT.resolve()) or sha(p)!=h:raise ValueError('Bound evidence drift '+rel)
    for rel in manifest['unavailable_paths']:
        if (ROOT/rel).exists():raise ValueError('Missing-evidence state drift '+rel)
    return manifest

def child():
    bind();initial=ram()
    exclusive(HERE/'CHILD_STARTED.json',dict(identity=identity(),preimport_gib=initial,actual_fits=0))
    if initial<5.9:
        exclusive(HERE/'CHILD_DEFERRED.json',dict(reason='preimport5.9GiB',available_gib=initial,actual_fits=0));return 20
    import numpy as np,torch
    torch.set_num_threads(1)
    spec=importlib.util.spec_from_file_location('_gated_cold_model',SOURCE/'main.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    if ram()<5:raise MemoryError('Runtime5GiB')
    with np.load(OLD/'selected_COLD_INPUT.npz',allow_pickle=False) as z:
        if set(z.files)!={'X','parent'}:raise ValueError('Target-free X,parent required')
        expected=np.load(OLD/'selected_EXPECTED.npy',allow_pickle=False)
        predicted=m.Model.load(OLD/'selected_model.pt').predict(z['X'],z['parent'])
        if not np.array_equal(predicted,expected) or not np.array_equal(predicted[:,0],z['parent'][:,0]) or not np.isfinite(predicted).all() or (predicted<=0).any():raise ValueError('Cold prediction contract')
    if ram()<5:raise MemoryError('Runtime5GiB')
    bind()
    with (HERE/'SELECTED_FRESH.npy').open('xb') as f:np.save(f,predicted,allow_pickle=False)
    exclusive(HERE/'CHILD_COMPLETE.json',dict(identity=identity(),actual_fits=0,selected_bitwise_equal=True,Iron_bitwise_equal=True,prediction_sha256=sha(HERE/'SELECTED_FRESH.npy'),outer_labels_read=False))
    return 0

def launch():
    bind();initial=ram()
    exclusive(HERE/'RECOVERY_STARTED.json',dict(identity=identity(),preimport_gib=initial,actual_fits=0))
    if initial<5.9:
        exclusive(HERE/'DEFERRED.json',dict(reason='preimport5.9GiB',available_gib=initial,actual_fits=0));return 20
    command=[sys.executable,'-X','utf8','-B',str(pathlib.Path(__file__).resolve()),'--child']
    with (HERE/'CHILD.log').open('x',encoding='utf-8') as log:
        p=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        exclusive(HERE/'CHILD_PROCESS.json',dict(pid=p.pid,requested_command=command,parent_identity=identity(),native_threads=1,actual_fits=0,identity_receipt='CHILD_STARTED.json contains exact OS command line and creation time'))
        code=p.wait()
    exclusive(HERE/'CHILD_EXIT.json',dict(returncode=code,actual_fits=0))
    bind()
    if code:
        exclusive(HERE/'RECOVERY_INCOMPLETE.json',dict(status='DEFERRED_OR_FAILED_NO_RETRY',returncode=code,actual_fits=0,paired_complete=False));return code
    exclusive(HERE/'REPORT.json',dict(status='SELECTED_COLD_EVIDENCE_RECOVERED_LOCAL_ONLY',actual_fits_this_recovery=0,prior_actual_fits=2,transitions_started=False,selected_fresh_bitwise=True,refit_recovered=False,terminal_learned_recovered=False,missing_saved_evidence=['refit','terminal_learned'],paired_complete=False,scientific_benefit_established=False,candidate=False,outer_labels_read=False,outer_scored=False,original_failure='resource admission, not scientific recipe failure',runtime_reserve_gib=5,preimport_minimum_gib=5.9,native_threads=1))
    return 0
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--child',action='store_true');args=parser.parse_args()
    try:code=child() if args.child else launch()
    except MemoryError as e:
        name='CHILD_DEFERRED.json' if args.child else 'DEFERRED.json'
        exclusive(HERE/name,dict(status='DEFERRED_RESOURCE_NO_RETRY',reason=str(e),available_gib=ram(),actual_fits=0));code=20
    except Exception as e:
        name='CHILD_ERROR.json' if args.child else 'ERROR.json'
        exclusive(HERE/name,dict(status='FAIL_CLOSED_NO_RETRY',error=str(e),traceback=traceback.format_exc(),actual_fits=0));code=1
    sys.exit(code)

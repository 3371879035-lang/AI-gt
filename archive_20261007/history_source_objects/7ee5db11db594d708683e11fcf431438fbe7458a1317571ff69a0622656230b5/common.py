import os,sys
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import ctypes,hashlib,importlib.util,json,pathlib,time
HERE=pathlib.Path(__file__).resolve().parents[1]
MODEL_SOURCE=HERE.parent
ROOT=MODEL_SOURCE.parents[1]
REPORTS=HERE/'REPORTS'
GATE=ROOT/'reviews/CORRUPTION_ORIGIN_SOURCE_ROOT_REVIEW.json'
SOURCE_HASH='94a32f3335b8d765cb391dbfe40896acf02e90e07b656186cc6d8454f858ddba'
INPUTS={'worker_template.py':'b59f109a5a4bbf8d947f1f24ed8f9ced4b77912bb5bf897802e7783ef14faa51','data/dataset.npz':'bb67ba7d846f9f0cd8fb3930b02cdab968a2c7f022ff322d5d8fb2a1d9d28841','data/protocol.json':'f95e0375746ebe7ab5c9f0f6e8837eafcadb4bad50f272b4ee31bba1a7227abd','data/parents_w07/dev0/predictions.npz':'359dd541c0391db5c7c445bae4ca0ef0248e9d73e55cce2ea6db5324c7ad891e','data/parents_w07/dev0/metadata.json':'afb9961381bf4cd242349a34146af036590396fc15835583a988b36a54a47434','service_objective/teacher_adapter.py':'2b83341b84f5badb28b2e5523872ba4acc7c3df6173e8c1bc89ff5b0a1e2ee42'}
def sha(path):return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
def write(path,value):
    path=pathlib.Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n','utf-8')
def available_gib():
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','avail','page','availpage','virt','availvirt','extended')]
    s=S();s.length=ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):raise OSError('RAM status')
    return s.avail/2**30

def bind_before_import(check_ram=True):
    if not GATE.exists():raise RuntimeError('ROOT_HELPER_GATE_PENDING')
    gate=json.loads(GATE.read_text('utf-8'))
    if gate.get('status')!='ROOT_SOURCE_APPROVED_FOR_ONE_PAIRED_INTERNAL_ENGINEERING':raise RuntimeError('Root gate not approved')
    if not {'corruption_origin.py','synthetic_contracts.py','numeric_contracts.py'}.issubset(gate['source_files']):raise ValueError('Required model/numeric source gate bindings')
    for name,digest in gate['source_files'].items():
        if sha(MODEL_SOURCE/name)!=digest:raise ValueError('Gated model source drift '+name)
    if set(gate['actual_engineering_source_files'])!={'SOURCE/common.py','SOURCE/worker.py','SOURCE/launch.py'}:raise ValueError('Incomplete helper gate binding')
    for name,digest in gate['actual_engineering_source_files'].items():
        if sha(HERE/name)!=digest:raise ValueError('Gated helper drift '+name)
    if sha(MODEL_SOURCE/'corruption_origin.py')!=SOURCE_HASH:raise ValueError('Mechanism drift')
    for name,digest in INPUTS.items():
        if sha(ROOT/name)!=digest:raise ValueError('Frozen input drift '+name)
    ram=available_gib()
    if check_ram and ram<5.9:raise RuntimeError('DEFERRED_PREIMPORT_RAM '+str(ram))
    return gate,ram

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def jsonable(value):
    if isinstance(value,dict):return {k:jsonable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [jsonable(v) for v in value]
    if hasattr(value,'tolist'):return value.tolist()
    return value

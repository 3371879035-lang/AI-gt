"""Shared metadata/ownership contracts; numerical imports are explicitly lazy."""
import hashlib, importlib.util, json, os, pathlib, sys
sys.dont_write_bytecode = True
H = pathlib.Path(__file__).resolve().parent
R = H.parents[1]
INPUT = R / 'assets/frozen_inputs'
ARMS = ('onehop_raw_labels', 'screened_multihop_labels')
STAGES = ('selected', 'refit')
CAPSULE_KEYS = {'fit_x','fit_time','fit_ids','names','query_x','query_parent','query_ids'}
SCI_HASH = '3b8165b694247bfa9ec02f8738817e975b54cd0659f4aa8a6dc815da31ea4814'

def sha(path):
    with pathlib.Path(path).open('rb') as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def read(path):return json.loads(pathlib.Path(path).read_text('utf-8-sig'))
def own(path):
    p=pathlib.Path(path).resolve()
    if not p.is_relative_to(H):raise ValueError('All scientific outputs stay in steel3 graph home')
    return p
def write(path,value,exclusive=False):
    p=own(path);p.parent.mkdir(parents=True,exist_ok=True)
    if exclusive:
        with p.open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,allow_nan=False)
    else:
        q=p.with_suffix(p.suffix+'.partial');q.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n','utf-8');os.replace(q,p)
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def kernel():return load(R/'research_kernel/boundaries.py','_graph_boundaries')
def rows_hash(ids):return kernel().row_hash(ids)
def stage_contract(meta):
    if meta['fold']!='dev0' or meta['stage'] not in STAGES:raise ValueError('Only fixed dev0 pilot')
    proof=kernel().stage_boundary(meta)
    expected=(1100,276) if meta['stage']=='selected' else (1376,689)
    if (len(meta['fit_ids']),len(meta['query_ids']))!=expected:raise ValueError('Canonical stage sizes')
    if meta['fit_hash']!=proof['fit_hash'] or meta['query_hash']!=proof['query_hash']:raise ValueError('Canonical row hashes')
    if meta['fields']!=sorted(CAPSULE_KEYS):raise ValueError('Query truth physically absent capsule fields')
    if meta['trained_targets']!=['Time'] or meta['units']!={'Iron':'ton','Time':'minute'}:raise ValueError('Raw Time science, native units')
    return proof
def gate(role,verify_inputs=False):
    ready=read(H/'READY.json');g=read(H/'ROOT_GATE.json')
    if (g.get('status')!='ROOT_APPROVED_FIXED_DEV0_GRAPH_PAIR' or g.get('ready_sha256')!=sha(H/'READY.json')
        or g.get('fit_calls')!=4 or g.get('sparse_solves')!=2 or g.get('fresh_states')!=4
        or g.get('source_accepted') is not True or g.get('query_truth_absent_from_fit_worker') is not True):
        raise ValueError('Separate ROOT science/source and finite actual gate required')
    if sha(H/'science.py')!=SCI_HASH:raise ValueError('Science recipe drift')
    for rel,digest in ready['source_hashes'].items():
        if sha(H/rel)!=digest:raise ValueError('Source drift: '+rel)
    for path,digest in ready['external_source_hashes'].items():
        if sha(path)!=digest:raise ValueError('Kernel/audit/decoder source drift')
    if verify_inputs:
        for path,digest in ready['input_hashes'].items():
            if sha(path)!=digest:raise ValueError('Frozen input drift')
    if (H/'STOP').exists() or (R/'STOP').exists():raise RuntimeError('STOP')
    return ready,g
def persisted(directory):
    d=own(directory);r=read(d/'PERSISTED.json')
    required={'MODEL.json','INPUT.npz','EXPECTED.npy','CURVES.json','SETTINGS.json'}
    if set(r['files'])!=required or r['science_sha256']!=SCI_HASH:raise ValueError('Exact save-before-cold receipt')
    for name,digest in r['files'].items():
        if sha(d/name)!=digest:raise ValueError('Persisted drift: '+name)
    if r['actual_fit_calls']!=1 or r['epochs']!=0:raise ValueError('One genuine terminal state')
    stage_contract(r['stage_boundary'])
    return r
def identity(helper):
    import psutil
    p=psutil.Process();return dict(pid=p.pid,create_time=p.create_time(),executable=p.exe(),cmdline=p.cmdline(),
                                  helper_sha256=sha(helper),source_sha256=SCI_HASH)
def lookup(pid):
    import psutil
    try:
        p=psutil.Process(pid);return dict(pid=p.pid,create_time=p.create_time(),executable=p.exe(),cmdline=p.cmdline(),rss_gib=p.memory_info().rss/2**30)
    except psutil.NoSuchProcess:return None
def primitives():return {n:load(H/'runtime_primitives'/n,'_graph_'+n[:-3]) for n in ('resource_guard.py','reservations.py','cold_attempts.py','execution_mutex.py')}
def reservation_contract(entry,me,token,helper_sha,start_path):
    required=('pid','create_time','executable','cmdline')
    if (entry.get('state')!='LAUNCHED' or entry.get('token')!=token
        or any(entry.get('identity',{}).get(k)!=me.get(k) for k in required)
        or any(k not in me for k in required) or entry.get('cmdline')!=me['cmdline']
        or entry.get('budget_gib')!=1.4 or entry.get('native_threads')!=1
        or entry.get('helper_sha256')!=helper_sha or entry.get('source_sha256')!=SCI_HASH
        or entry.get('start_path')!=str(start_path)):
        raise ValueError('Exact token/PID/create/exe/cmd/helper/science/budget/native/start reservation')
    return True
def verify_reservation(helper,start_path,token):
    # Same finite registration-race wait as the previously reviewed adapter.
    # No official input/model/array IO occurs before this check.
    import time
    me=identity(helper);deadline=time.monotonic()+5
    ledger=R/'runtime/OWNED_START_RESERVATIONS/LEDGER.json'
    while True:
        if ledger.exists():
            found=[e for e in read(ledger)['entries'] if e.get('state')=='LAUNCHED' and e.get('identity',{}).get('pid')==me['pid']]
            if found:
                if len(found)!=1:raise ValueError('Unique owned reservation required')
                reservation_contract(found[0],me,token,sha(helper),start_path);return found[0]
        if time.monotonic()>=deadline:raise ValueError('No registered owned reservation; zero fit/load')
        time.sleep(.05)
def free():
    import ctypes
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','avail','page','availpage','virt','availvirt','extended')]
    s=S();s.length=ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):raise OSError('RAM query failed')
    return s.avail/2**30
def guard(p):
    import psutil
    n=os.cpu_count() or 1;settings=profile()
    return p['resource_guard.py'].PeriodicGuard(free,lambda:psutil.cpu_percent(interval=.15)*n/100,n,period=1.,
        cpu_cap=settings['total_cpu_cap'],minimum_gib=settings['preimport_min_gib'],reserve_gib=settings['runtime_reserve_gib'])
def profile():
    settings=read(R/'SETTINGS.json');cap=settings['total_cpu_cap']
    if (type(cap)is not int or not 1<=cap<=(os.cpu_count() or 1) or settings['native_threads_per_worker']!=1
        or settings['preimport_min_gib']<5.9 or settings['runtime_reserve_gib']<5 or settings['default_unknown_worker_gib']!=1.4):
        raise ValueError('Explicit CPU setting, native1, minimum RAM reserves and bounded worker budget')
    return settings
def native():
    for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[n]='1'
def native_check():
    from threadpoolctl import threadpool_info,threadpool_limits
    held=threadpool_limits(limits=1);info=threadpool_info()
    if not info or any(x['num_threads']!=1 for x in info):raise RuntimeError('Measured native1 required')
    return held,info

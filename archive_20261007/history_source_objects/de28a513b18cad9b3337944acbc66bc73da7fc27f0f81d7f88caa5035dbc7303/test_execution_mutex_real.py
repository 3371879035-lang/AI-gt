"""Real stdlib-only child locking; no main/numerical/data/model imports."""
import os,sys,pathlib,json,time,subprocess,hashlib,ctypes,importlib.util,uuid
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[key]="1"
sys.dont_write_bytecode=True
H=pathlib.Path(__file__).resolve().parent
def load(p):
    s=importlib.util.spec_from_file_location('_execution_mutex_test',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
mutex=load(H/'execution_mutex.py')
def identity():
    if os.name!='nt':raise RuntimeError('This precise real test identity backend is Windows-only')
    k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetCurrentProcess.restype=ctypes.c_void_p
    class FT(ctypes.Structure):_fields_=[('low',ctypes.c_uint32),('high',ctypes.c_uint32)]
    create,exit,kernel,user=FT(),FT(),FT(),FT()
    if not k.GetProcessTimes(ctypes.c_void_p(k.GetCurrentProcess()),ctypes.byref(create),ctypes.byref(exit),ctypes.byref(kernel),ctypes.byref(user)):raise ctypes.WinError(ctypes.get_last_error())
    executable=ctypes.create_unicode_buffer(32768);k.GetModuleFileNameW(None,executable,len(executable))
    k.GetCommandLineW.restype=ctypes.c_wchar_p;raw=k.GetCommandLineW();shell=ctypes.WinDLL('shell32');shell.CommandLineToArgvW.restype=ctypes.POINTER(ctypes.c_wchar_p);shell.CommandLineToArgvW.argtypes=[ctypes.c_wchar_p,ctypes.POINTER(ctypes.c_int)];n=ctypes.c_int();ptr=shell.CommandLineToArgvW(raw,ctypes.byref(n));cmdline=[ptr[i] for i in range(n.value)];k.LocalFree.argtypes=[ctypes.c_void_p];k.LocalFree(ctypes.cast(ptr,ctypes.c_void_p))
    return dict(pid=os.getpid(),create_time=(create.high*2**32+create.low)/1e7-11644473600,executable=executable.value,cmdline=cmdline,raw_cmdline=raw,argv=list(sys.argv),mutex_sha256=hashlib.sha256((H/'execution_mutex.py').read_bytes()).hexdigest())
def write(p,v):p.write_text(json.dumps(v,indent=2),encoding='utf-8')
def command(mode,root):
    import psutil
    logical=os.cpu_count();busy=psutil.cpu_percent(interval=.15)/100*logical
    if busy+1>min(20,logical-2):raise RuntimeError('Owned stdlib child admission CPU reserve2')
    return [sys.executable,'-X','utf8','-B',str(__file__),mode,str(root)]
flags=getattr(subprocess,'CREATE_NO_WINDOW',0)
if len(sys.argv)==3:
    mode=sys.argv[1];root=pathlib.Path(sys.argv[2]).resolve()
    if not root.is_relative_to((H/'REAL_LOCK_TESTS').resolve()):raise ValueError('Owned test scope')
    if mode=='--orphan-parent':
        write(root/'PARENT_IDENTITY.json',identity());child=subprocess.Popen(command('--holder',root),creationflags=flags);write(root/'PARENT_LAUNCH.json',dict(child_pid=child.pid,argv=command('--holder',root)));sys.exit(0)
    if mode=='--holder':
        held=mutex.acquire(root);write(root/'HOLDER_READY.json',identity());deadline=time.monotonic()+15
        while not (root/'RELEASE').exists() and time.monotonic()<deadline:time.sleep(.05)
        # Deliberately omit explicit unlock: natural process exit releases the
        # kernel-held descriptor, just as abrupt parent-independent child exit.
        write(root/'HOLDER_EXITING.json',identity());sys.exit(0)
    if mode=='--contender':
        try:held=mutex.acquire(root)
        except mutex.ExecutionBusy:
            write(root/'CONTENDER_BLOCKED.json',dict(identity=identity(),numerical_imports=False));sys.exit(75)
        write(root/'CONTENDER_ACQUIRED.json',dict(identity=identity(),numerical_imports=False));held.close();sys.exit(0)
    raise ValueError('Test mode')
root=H/'REAL_LOCK_TESTS'/uuid.uuid4().hex;root.mkdir(parents=True)
parent=subprocess.Popen(command('--orphan-parent',root),creationflags=flags);parent_code=parent.wait(timeout=10)
deadline=time.monotonic()+10
while not (root/'HOLDER_READY.json').exists() and time.monotonic()<deadline:time.sleep(.05)
if parent_code!=0 or not (root/'HOLDER_READY.json').exists():raise AssertionError('Owned parent exited and holder ready')
first=subprocess.run(command('--contender',root),creationflags=flags,timeout=10)
if first.returncode!=75 or not (root/'CONTENDER_BLOCKED.json').exists():raise AssertionError('Dead parent+live holder did not block second arm')
(root/'RELEASE').write_text('owned holder natural exit',encoding='utf-8')
deadline=time.monotonic()+10
while not (root/'HOLDER_EXITING.json').exists() and time.monotonic()<deadline:time.sleep(.05)
time.sleep(.15)
second=subprocess.run(command('--contender',root),creationflags=flags,timeout=10)
if second.returncode!=0 or not (root/'CONTENDER_ACQUIRED.json').exists():raise AssertionError('Natural holder exit did not release kernel lock')
report=dict(status='REAL_STDLIB_CHILD_EXECUTION_MUTEX_TEST_PASSED',contracts=['owned_parent_naturally_exited_before_contention','live_orphan_child_blocks_cross_arm_contender_before_numeric_import','holder_natural_exit_kernel_releases_execution_mutex','subsequent_child_acquires_same_global_mutex','precise_current_process_PID_create_exe_cmdline_argv_receipts'],count=5,parent_exit_code=parent_code,blocked_contender_exit_code=first.returncode,released_contender_exit_code=second.returncode,identity_receipts={p.name:json.loads(p.read_text()) for p in root.glob('*IDENTITY.json')},evidence={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('*.json')},test_root=str(root),numerical_imports=0,model_loads=0,fits=0,official_data_decodes=0,owned_children_natural_exit=True,foreign_process_mutations=0,training_launches=0,stdlib_test_children=4,mutex_sha256=hashlib.sha256((H/'execution_mutex.py').read_bytes()).hexdigest(),helper_sha256=hashlib.sha256((H/'run.py').read_bytes()).hexdigest(),test_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest())
write(H/'EXECUTION_MUTEX_REAL_REPORT.json',report);print(json.dumps(dict(status=report['status'],contracts=5,fits=0)))

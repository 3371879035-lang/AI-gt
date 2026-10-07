import os,sys,pathlib,json,hashlib,ctypes,time,runpy,traceback,subprocess
sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
O=pathlib.Path(__file__).resolve().parent
H=O.parent.parent/'model_dream/after_adaptive_knot_depth_feedback'
files={'source':H/'main.py','runner':H/'synthetic_contracts.py','helper_never_executed':H/'actual_engineering/run.py'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
record=dict(status='STARTING_SYNTHETIC_ONLY',pid=os.getpid(),executable=sys.executable,argv=sys.argv,source_hashes={k:sha(v) for k,v in files.items()},official_fits=0,official_data_or_models_loaded=False,actual_1024_training_verified=False,fresh_actual_cold_verified=False,helper_executed=False,groups=[],samples=[])
for n in ('SYNTHETIC_REPORT.json','SYNTHETIC_ATTEMPT_1.json'):
 p=H/n;q=O/('PRIOR_'+n)
 if q.exists():raise RuntimeError('Refuse overwrite prior backup')
 q.write_bytes(p.read_bytes());record.setdefault('prior_bytes_hashes',{})[n]=sha(q)
cmd=f"Get-CimInstance Win32_Process -Filter 'ProcessId = {os.getpid()}' | Select-Object ProcessId,CreationDate,ExecutablePath,CommandLine | ConvertTo-Json -Compress"
record['process_binding']=json.loads(subprocess.check_output(['powershell','-NoProfile','-Command',cmd],text=True,encoding='utf-8'))
def free():
 class S(ctypes.Structure):
  _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(k,ctypes.c_ulonglong) for k in ('total','avail','page','availpage','virt','availvirt','extended')]
 s=S();s.length=ctypes.sizeof(s);ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s));return s.avail/2**30
def cpu_ticks():
 a,b,c=ctypes.c_ulonglong(),ctypes.c_ulonglong(),ctypes.c_ulonglong();ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(a),ctypes.byref(b),ctypes.byref(c));return a.value,b.value+c.value
def cpu_delta(a,b):return 100*(1-(b[0]-a[0])/max(1,b[1]-a[1]))
def save(): (O/'NUMERIC_EXECUTION_RECEIPT.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n',encoding='utf-8')
a=cpu_ticks();time.sleep(1);b=cpu_ticks();initial=free();initial_cpu=cpu_delta(a,b)
record['single_admission']=dict(available_gib=initial,cpu_percent=initial_cpu,ram_threshold_gib=5.9,cpu_threshold_percent=20,numeric_modules_loaded=any(k in sys.modules for k in ('numpy','torch')))
if initial<5.9 or initial_cpu>20:
 record['status']='DEFERRED_SINGLE_ADMISSION_NO_RETRY';save();print(json.dumps(record));sys.exit(0)
last_tick=b;last_time=time.monotonic();minimum=initial;runner=str(files['runner']);source=str(files['source'])
def trace(frame,event,arg):
 global last_tick,last_time,minimum
 if frame.f_code.co_filename==runner:
  record['groups']=list(frame.f_globals.get('groups',[]))
 if frame.f_code.co_filename in (runner,source):
  now=time.monotonic()
  if now-last_time>=.25 or (frame.f_code.co_name=='guard' and event=='call'):
   ram=free();minimum=min(minimum,ram)
   sample=dict(available_gib=ram,elapsed_seconds=now-started,numpy_loaded='numpy' in sys.modules,torch_loaded='torch' in sys.modules)
   if now-last_time>=.25:
    tick=cpu_ticks();sample['cpu_percent']=cpu_delta(last_tick,tick);last_tick=tick;last_time=now
   record['samples'].append(sample)
   if ram<5:raise MemoryError('Outer runtime reserve below5GiB')
   if sample.get('cpu_percent',0)>22:raise RuntimeError('Outer runtime CPU above22percent')
 return trace
started=time.monotonic()
try:
 sys.settrace(trace);ns=runpy.run_path(runner,run_name='__main__');sys.settrace(None)
 record['groups']=ns['groups'];record['status']='SYNTHETIC_ONLY_PASS';record['new_runner_report_sha256']=sha(H/'SYNTHETIC_REPORT.json')
 record['native_threads']=ns['torch'].get_num_threads()
 from threadpoolctl import threadpool_info
 record['native_threadpools']=threadpool_info()
except BaseException as e:
 sys.settrace(None);record['status']='SYNTHETIC_NUMERIC_FAILED';record['error_type']=type(e).__name__;record['error']=str(e);record['traceback']=traceback.format_exc()
finally:
 record['minimum_observed_available_gib']=minimum;record['completed_groups']=len(record['groups']);record['elapsed_seconds']=time.monotonic()-started;record['final_hashes']={k:sha(v) for k,v in files.items()};save();print(json.dumps(record,indent=2))

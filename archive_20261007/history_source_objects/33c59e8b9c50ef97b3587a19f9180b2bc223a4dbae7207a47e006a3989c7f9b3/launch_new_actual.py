"""Launch only the two reviewed finite owned pilots; no duplicate processes."""
from pathlib import Path
import os,sys,json,subprocess
import psutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runner import put,sha,now,identity,alive,read
CONFIG={
 'P11':('model_dream/after_p8_feedback/actual_engineering/run.py','e2f18b82942c78a61079f7fe5f9f42924e3e9f62eb3dbfbc9821fb54ccf128f6','reviews/SOBOLEV_COMPONENT_SOURCE_ROOT_REVIEW.json'),
 'transport':('model_dream/after_p9_feedback/actual_engineering/SOURCE/launch.py','28c061a1035900fc1d0eafcb58934d801431c6a02d5b88817959d9d7ea476694','reviews/RESPONSE_TRANSPORT_SOURCE_ROOT_REVIEW.json')}
key=sys.argv[1];relative,h,gate=CONFIG[key];script=ROOT/relative
assert sha(script)==h and read(ROOT/gate)['status']=='ROOT_SOURCE_APPROVED_FOR_ONE_PAIRED_INTERNAL_ENGINEERING'
cmd=['D:\\python\\python.exe','-X','utf8','-B',str(script)]
existing=[]
for p in psutil.process_iter(['pid','cmdline']):
 try:
  if p.info['cmdline']==cmd:existing.append(identity(p.pid))
 except (psutil.NoSuchProcess,psutil.AccessDenied):pass
record_path=ROOT/'runtime'/(key+'_ACTUAL_PROCESS.json')
if existing:
 put(record_path,dict(status='already_running_no_duplicate',time=now(),processes=existing,source_sha256=h))
 print(json.dumps(read(record_path)));sys.exit(0)
if read(record_path):raise RuntimeError('Prior finite pilot launch exists; root reviews result or fault before recovery')
available=psutil.virtual_memory().available/2**30;busy=psutil.cpu_percent(1)*(psutil.cpu_count() or 1)/100
if available<5.9 or busy+1>20:
 print(json.dumps(dict(status='DEFERRED_RESOURCE_NO_LAUNCH',available_gib=available,used_cpu_cores=busy)));sys.exit(0)
env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
with (ROOT/'logs'/(key+'_ACTUAL_LAUNCH.log')).open('ab') as log:
 p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
ident=identity(p.pid);assert ident['cmdline']==cmd and ident['exe'].lower()=='d:\\python\\python.exe'
put(record_path,dict(status='launched',time=now(),**ident,source_sha256=h,root_gate_sha256=sha(ROOT/gate),initial_available_gib=available,initial_total_busy_cores=busy,finite_pilot=True,outer_scored=False))
print(json.dumps(read(record_path)))

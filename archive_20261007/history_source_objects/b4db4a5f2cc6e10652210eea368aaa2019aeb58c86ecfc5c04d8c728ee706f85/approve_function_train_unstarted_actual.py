from pathlib import Path
import ast,json,hashlib,shutil,subprocess,os,psutil
from datetime import datetime,timezone
R=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text('utf-8'))
def write(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n','utf-8')
S=R/'model_dream/after_corruption_diagnostic_feedback';A=S/'unstarted_transitions_engineering';F=S/'frozen_unstarted_transitions_engineering_8addbbd965b2'
expected={'run.py':'8addbbd965b236d4041bc3f896adb6d124ff1b0b045a83a4424375fe2aac3ce3','PROTOCOL.json':'9cb3766271b425ad39dec3ef464ed7f848df6e5c5dcb36c55dd1eb84b2643c27','SOURCE_MANIFEST.json':'5cca41d95f1794d51831e988267a823608f2889999dda6ddfea18178079d8f7e','AST_REPORT.json':'87c869bcfca62a15b422865a03a22ddd9e65b150b779876e8a6370f2f1863650'}
assert all(sha(A/n)==h for n,h in expected.items());assert not F.exists() and not (S/'actual_engineering/PRIVATE/transitions').exists() and not (A/'PRIVATE/transitions/START.json').exists()
manifest=read(A/'SOURCE_MANIFEST.json');assert all(sha(R/n)==h for n,h in manifest['bound_sha256'].items())
ast.parse((A/'run.py').read_text('utf-8'));protocol=read(A/'PROTOCOL.json');assert protocol['fits_pending_separate_root_approval']==2 and protocol['maximum_optimizer_epochs']==800
F.mkdir()
for n in expected:shutil.copyfile(A/n,F/n)
G=R/'reviews/FUNCTION_TRAIN_UNSTARTED_TRANSITIONS_ROOT_GATE.json'
write(G,dict(status='ROOT_APPROVED_ONE_UNSTARTED_TRANSITIONS_SELECTION_OWNREFIT',time=datetime.now(timezone.utc).isoformat(),snapshot=str(F),actual_fits_authorized=2,root_read_entire_helper_and_protocol=True,helper_sha256=sha(F/'run.py'),protocol_sha256=sha(F/'PROTOCOL.json'),manifest_sha256=sha(F/'SOURCE_MANIFEST.json'),AST_report_sha256=sha(F/'AST_REPORT.json'),original_scientific_source_sha256=sha(S/'main.py'),science_changed=False,maximum_optimizer_epochs=800,maximum_origin_solves=50,original_diagonal_never_refit_or_repeated=True,original_transitions_directory_absent=True,source_main_external_but_exact_manifest_bound=True,outer_labels_decoded=False,outer_scored=False,paired_complete=False,candidate=False))
command=[r'D:\python\python.exe','-X','utf8','-B',str(F/'run.py'),'--actual','--arm','transitions']
for p in psutil.process_iter(['cmdline']):
 try:
  if p.info['cmdline']==command:raise RuntimeError('Exact process already exists')
 except (psutil.NoSuchProcess,psutil.AccessDenied):pass
available=psutil.virtual_memory().available/2**30;busy=psutil.cpu_percent(interval=1)/100*psutil.cpu_count()
record=R/'runtime/function_train_transitions_ACTUAL_PROCESS.json'
if available<5.9 or busy+2>20:
 write(record,dict(status='DEFERRED_RESOURCE',available_gib=available,total_used_cpu_cores=busy));print(record.read_text('utf-8'));raise SystemExit(0)
env=dict(os.environ)
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):env[k]='1'
log=R/'runtime/function_train_transitions_ACTUAL_LOG.txt'
with log.open('w',encoding='utf-8') as output:p=subprocess.Popen(command,cwd=F,env=env,stdout=output,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
proc=psutil.Process(p.pid);assert proc.cmdline()==command
write(record,dict(status='ACTUAL_EXECUTION_LAUNCHED_NOT_BENEFIT',time=datetime.now(timezone.utc).isoformat(),pid=proc.pid,create_time=proc.create_time(),exe=proc.exe(),cmdline=proc.cmdline(),helper_sha256=sha(F/'run.py'),source_gate_sha256=sha(G),prelaunch_available_gib=available,prelaunch_total_used_cpu_cores=busy,native_threads=1,outer_scored=False,log=str(log)))
print(record.read_text('utf-8'))

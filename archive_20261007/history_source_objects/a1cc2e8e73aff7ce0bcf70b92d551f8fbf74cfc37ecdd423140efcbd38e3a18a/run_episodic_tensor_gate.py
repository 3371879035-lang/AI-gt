"""One source-bound generated tensor contract; zero official fits or labels."""
from pathlib import Path
import datetime, hashlib, json, os, subprocess, sys
import psutil
R=Path(__file__).resolve().parents[1]
P=R/'model_dream/after_iron_lattice_feedback'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text('utf-8-sig'))
def put(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
expected='10e820fee7b81ddab3526af0e5c9e3c3aa75493dd07e7481fa6814813389c213'
assert sha(P/'main.py')==expected
assert sha(P/'test_tensor_contracts.py')=='d57ff6dc4b25fa5aae9ef6a543d0fee9eac0c8b19f4c744eaf4981da21979700'
assert not (P/'ROOT_SYNTHETIC_STARTED.json').exists() and not (P/'TENSOR_REPORT.json').exists(), 'No duplicate generated fitting'
source=(P/'main.py').read_text('utf-8')
assert 'torch.get_num_interop_threads()' in source and 'torch.get_num_threads()' in source
free=psutil.virtual_memory().available/2**30
busy=psutil.cpu_percent(interval=.5)/100*psutil.cpu_count()
if free<6.4 or busy+1>20:
    print(json.dumps(dict(status='DEFERRED_RESOURCE_NO_TENSOR_IMPORT',available_gib=free,busy_cores=busy)))
    sys.exit(0)
gate=dict(status='ROOT_APPROVED_ONE_GENERATED_TENSOR_CONTRACT',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),main_sha256=expected,
    test_sha256=sha(P/'test_tensor_contracts.py'),root_read_complete_source_protocol=True,root_read_mechanical_changes=True,
    prior_peer_source_review=sha(R/'reviews/EPISODIC_TRANSFER_INDEPENDENT_SOURCE_REVIEW.json'),
    available_gib=free,used_cpu_cores=busy,generated_fitcalls=4,generated_updates=8,generated_VJPs=16,
    official_fit_authorized=False,official_targets_authorized=False,automatic_retry=False)
put(P/'ROOT_SYNTHETIC_GATE.json',gate)
put(P/'ROOT_SYNTHETIC_STARTED.json',dict(time=gate['time'],gate_sha256=sha(P/'ROOT_SYNTHETIC_GATE.json'),scope='One generated-only numerical contract, no worker official data'))
env=os.environ.copy()
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):env[name]='1'
with (P/'TENSOR_CONTRACT_LAUNCH.log').open('x',encoding='utf-8') as log:
    result=subprocess.run([sys.executable,'-X','utf8','-B',str(P/'test_tensor_contracts.py')],cwd=P,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
if result.returncode:
    put(R/'reviews/EPISODIC_TENSOR_FAILURE.json',dict(status='GENERATED_CONTRACT_FAILURE_PRESERVED_NO_RETRY',exit_code=result.returncode,log_sha256=sha(P/'TENSOR_CONTRACT_LAUNCH.log'),officialfits=0))
    raise RuntimeError('Generated numerical contract failed; preserved log, no retry')
report=read(P/'TENSOR_REPORT.json')
assert report['status']=='GENERATED_TENSOR_PASS' and report['generated_fitcalls']==4 and report['generated_updates']==8 and report['training_VJPs']==16 and report['officialfits']==0
put(R/'reviews/EPISODIC_ROOT_TENSOR_REVIEW.json',dict(status='ONE_GENERATED_TENSOR_CONTRACT_ACTUALLY_PASS_NOT_OFFICIAL_TRAINING',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    main_sha256=expected,test_sha256=sha(P/'test_tensor_contracts.py'),report_sha256=sha(P/'TENSOR_REPORT.json'),gate_sha256=sha(P/'ROOT_SYNTHETIC_GATE.json'),
    generated_fitcalls=4,generated_updates=8,generated_VJPs=16,officialfits=0,
    limits=['Toy two-spout firstorder backend/save-load/determinism worked','Actual selection/finalizer/8freshchild contract still needs frozen caller','No official performance or generalization benefit established']))
print(json.dumps(dict(status='GENERATED_TENSOR_PASS',official_fits=0,generated_updates=8,report_sha256=sha(P/'TENSOR_REPORT.json'))))

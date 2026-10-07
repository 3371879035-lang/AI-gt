"""One passed model-selected episodic pilot; cached ancestors, preflight, no fit retry."""
from pathlib import Path
import datetime,hashlib,importlib.util,json,shutil,subprocess,sys
import psutil
R=Path(__file__).resolve().parents[1];P=R/'model_dream/after_iron_lattice_feedback'
F=R/'model_dream/frozen_episodic_94131dfff7a6';H=F/'actual_engineering';receipt=R/'runtime/episodic_ACTUAL_PROCESS.json'
def read(p):return json.loads(p.read_text('utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
if F.exists() or receipt.exists():raise RuntimeError('Existing freeze/start, no duplicate pilot')
science_peer=R/'reviews/EPISODIC_TRANSFER_INDEPENDENT_SOURCE_REVIEW.json';runtime_peer=R/'reviews/EPISODIC_RUNTIME_INDEPENDENT_REVIEW.json'
sp=read(science_peer);hp=read(runtime_peer)
assert not sp.get('blockers') and not hp.get('blockers')
assert sha(P/'main.py')=='10e820fee7b81ddab3526af0e5c9e3c3aa75493dd07e7481fa6814813389c213'
assert sha(P/'actual_engineering/run.py')=='94131dfff7a6a8ff16f6f069fafcd6bc954af026e019e900a0eed306446e5224'
tr=read(P/'TENSOR_REPORT.json');assert tr['status']=='GENERATED_TENSOR_PASS' and tr['officialfits']==0
assert sha(P/'TENSOR_REPORT.json')==read(R/'reviews/EPISODIC_ROOT_TENSOR_REVIEW.json')['report_sha256']
files=read(P/'MANIFEST.json')['files']
for name,digest in files.items():assert sha(P/name)==digest,name
files={**files,'MANIFEST.json':sha(P/'MANIFEST.json'),'TENSOR_REPORT.json':sha(P/'TENSOR_REPORT.json')}
base='model_dream/after_parent_interval_feedback/runtime_v2/'
inputs=['data/dataset.npz','data/protocol.json','data/parents_w07/dev0/predictions.npz','data/parents_w07/dev0/metadata.json','worker_template.py','service_objective/teacher_adapter.py']+[base+n for n in ('resource_guard.py','cold_attempts.py','execution_mutex.py','reservations.py')]
bindings={n:sha(R/n) for n in inputs}
audits=['reviews/LATENT_POOL_PARENT_ROOT_BOUNDARY_AUDIT.json','reviews/LATENT_POOL_PARENT_ROOT_BOUNDARY_COMPACT.json','reviews/LATENT_POOL_RUNTIME_V3_INDEPENDENT_REVIEW.json','reviews/PARENT_WORLD_DIAGNOSTIC_ROOT_RESULT_REVIEW.json','reviews/PARENT_INTERVAL_ROOT_ENGINEERING_RESULT_REVIEW.json','reviews/EPISODIC_TRANSFER_INDEPENDENT_SOURCE_REVIEW.json','reviews/EPISODIC_RUNTIME_INDEPENDENT_REVIEW.json','reviews/EPISODIC_ROOT_TENSOR_REVIEW.json']
compact=read(R/audits[1]);assert compact['check_count']==4678 and not compact['failed'] and compact['metadata_sha256']==bindings['data/parents_w07/dev0/metadata.json']
assert compact['complete_local_evidence_sha256']==sha(R/audits[0])
F.mkdir()
for name in files:
    dst=F/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(P/name,dst)
gate=dict(status='ROOT_APPROVED_ONE_PAIRED_INTERNAL_ENGINEERING',time=now(),helper_sha256=sha(H/'run.py'),
    source_files={n:sha(F/n) for n in files},input_bindings=bindings,audit_bindings={n:sha(R/n) for n in audits},
    parent_recipe_hash=compact['parent_recipe_hash'],root_verified_fit_parent_row_excluded=True,root_verified_query_parent_excluded=True,
    worker_budget_gib=1.4,native_threads=1,preimport_minimum_gib=5.9,runtime_reserve_gib=5,total_logical_core_cap=20,
    arms=['unadapted','adapted'],original_worker_fitcalls=4,max_optimizer_updates=512,max_training_VJPs=1024,
    outer_labels_authorized=False,automatic_fit_retry=False,
    root_read_complete_scientific_source=True,root_read_minimal_runtime_diff=True,
    limits=['Global fit prep/labelcenter/teacher shared across episodes, not honest entire domain-OOF',
        'Firstorder detached-gradient average, not exact gradient of bilevel objective',
        'Source-only synthetic test not evidence of prediction benefit',
        'Canonical reuseddev0 internal selection then ownrefit, outertargetNaN',
        'Normal pair only; manualcold forbidden while sibling fit alive',
        'External immutable primitive paths disclosed and hashed, not portable competition artifact'])
put(H/'ROOT_GATE.json',gate)
spec=importlib.util.spec_from_file_location('_episodic_preflight',H/'run.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);module.gate()
put(R/'reviews/EPISODIC_ROOT_FREEZE_REVIEW.json',dict(status='ROOT_AND_PEER_SOURCE_NUMERIC_CONTRACT_PASS_FROZEN_PREFLIGHT_PASS',time=now(),
    source_sha256=sha(F/'main.py'),helper_sha256=sha(H/'run.py'),gate_sha256=sha(H/'ROOT_GATE.json'),source_files=gate['source_files'],
    independent_science_review_sha256=sha(science_peer),independent_runtime_review_sha256=sha(runtime_peer),
    actual_fits=0,generated_fits=4,generated_updates=8,generated_VJPs=16,parent_boundary_checks=4678,limits=gate['limits']))
free=psutil.virtual_memory().available/2**30;busy=psutil.cpu_percent(interval=.5)/100*psutil.cpu_count()
if free<6.4 or busy+1>20:
    put(R/'reviews/EPISODIC_LAUNCH_DEFERRED.json',dict(status='FROZEN_PREFLIGHT_RESOURCE_DEFERRED_NO_FIT',time=now(),free_gib=free,used_cores=busy));print('FROZEN_PREFLIGHT_RESOURCE_DEFERRED');sys.exit(0)
cmd=[sys.executable,'-X','utf8','-B',str(H/'run.py'),'--pair']
with (H/'PAIR_LAUNCH.log').open('x',encoding='utf-8') as log:
    child=subprocess.Popen(cmd,cwd=R,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));q=psutil.Process(child.pid)
    v=dict(status='LAUNCHED_ONE_EPISODIC_FINITE_INTERNAL_PAIR',time=now(),pid=q.pid,create_time=q.create_time(),exe=q.exe(),cmdline=q.cmdline(),argv=cmd,
        source_sha256=sha(F/'main.py'),helper_sha256=sha(H/'run.py'),gate_sha256=sha(H/'ROOT_GATE.json'),output_directory=str(H),
        prelaunch_available_gib=free,prelaunch_used_cores=busy,outer_scored=False,automatic_fit_retry=False,new_official_gain=False)
    with receipt.open('x',encoding='utf-8') as out:json.dump(v,out,ensure_ascii=False,indent=2)
print(json.dumps(v,ensure_ascii=False))

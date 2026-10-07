"""Root-only source script for one locked episodic12 reuseddev1 replication; do not execute without root review."""
from pathlib import Path
import datetime,hashlib,importlib.util,json,shutil,subprocess,sys
import psutil
R=Path(__file__).resolve().parents[1];P=R/'model_dream/after_episodic_feedback'
F=R/'model_dream/frozen_episodic_fixed12_4c1e4625c7a9';H=F/'actual_engineering';receipt=R/'runtime/episodic_fixed12_ACTUAL_PROCESS.json'
def read(p):return json.loads(p.read_text('utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
if F.exists() or receipt.exists():raise RuntimeError('Existing freeze/start, no duplicate pilot')
science_peer=R/'reviews/EPISODIC_TRANSFER_INDEPENDENT_SOURCE_REVIEW.json';runtime_peer=R/'reviews/EPISODIC_FIXED12_RUNTIME_INDEPENDENT_REVIEW.json'
sp=read(science_peer);hp=read(runtime_peer)
assert sp.get('source_approved') is True and hp.get('sourceapproved') is True and not sp.get('blockers') and not hp.get('blockers')
assert hp.get('helper_sha256')=='4c1e4625c7a93b40838c5f1cc45f3b07a93f26b2e7f58262235c001b10acbf60' and hp.get('main_sha256')=='f4e3e83a2c80ed711c97ddc24aa71faa6437b392edcf16d6115293d8a12b7e06'
assert sha(P/'main.py')=='f4e3e83a2c80ed711c97ddc24aa71faa6437b392edcf16d6115293d8a12b7e06'
assert sha(P/'science/episodic_base.py')=='10e820fee7b81ddab3526af0e5c9e3c3aa75493dd07e7481fa6814813389c213'
assert sha(P/'actual_engineering/run.py')=='4c1e4625c7a93b40838c5f1cc45f3b07a93f26b2e7f58262235c001b10acbf60'
originroot=R/'model_dream/frozen_episodic_94131dfff7a6'
tr=read(originroot/'TENSOR_REPORT.json');assert tr['status']=='GENERATED_TENSOR_PASS' and tr['officialfits']==0
assert sha(originroot/'TENSOR_REPORT.json')==read(R/'reviews/EPISODIC_ROOT_TENSOR_REVIEW.json')['report_sha256']
for name in ('GENERATED_REPORT.json','actual_engineering/GENERATED_CALLER_REPORT.json'):
    generated=read(P/name)
    assert generated['status']=='GENERATED_LOCKED_WRAPPER_PASS' and generated['officialfits']==0 and generated['numeric_imports']==0 and generated['main_sha256']==sha(P/'main.py') and generated['helper_sha256']==sha(P/'actual_engineering/run.py')
originrel='model_dream/frozen_episodic_94131dfff7a6/actual_engineering/PRIVATE/unadapted/CURVES.json'
origin=read(R/originrel)['selection']
assert min(origin,key=lambda v:v['selection_time_mae_min'])['epoch']==12
files=read(P/'MANIFEST.json')['files']
for name,digest in files.items():assert sha(P/name)==digest,name
files={**files,'MANIFEST.json':sha(P/'MANIFEST.json')}
base='model_dream/after_parent_interval_feedback/runtime_v2/'
inputs=['data/dataset.npz','data/protocol.json','data/parents_w07/dev1/predictions.npz','data/parents_w07/dev1/metadata.json','worker_template.py','service_objective/teacher_adapter.py']+[base+n for n in ('resource_guard.py','cold_attempts.py','execution_mutex.py','reservations.py')]
bindings={n:sha(R/n) for n in inputs}
auditrel='model_dream/frozen_companion_fixed26_767640b47ce4/actual_engineering/DEV1_PARENT_BOUNDARY_AUDIT.json'
auditorrel='model_dream/frozen_companion_fixed26_767640b47ce4/actual_engineering/audit_dev1_parent.py'
audits=[auditrel,auditorrel,originrel,'reviews/LATENT_POOL_RUNTIME_V3_INDEPENDENT_REVIEW.json','reviews/PARENT_WORLD_DIAGNOSTIC_ROOT_RESULT_REVIEW.json','reviews/CONTROL12_ROOT_ENGINEERING_RESULT_REVIEW.json','reviews/EPISODIC_TRANSFER_INDEPENDENT_SOURCE_REVIEW.json','reviews/EPISODIC_FIXED12_RUNTIME_INDEPENDENT_REVIEW.json','reviews/EPISODIC_ROOT_TENSOR_REVIEW.json','model_dream/frozen_episodic_94131dfff7a6/TENSOR_REPORT.json']
compact=read(R/auditrel)
assert compact['status']=='ROOT_METADATA_BOUNDARY_VERIFIED' and compact['check_count']==4680 and not compact['failed'] and compact['metadata_sha256']==bindings['data/parents_w07/dev1/metadata.json'] and compact['auditor_sha256']==sha(R/auditorrel)
F.mkdir()
for name in files:
    dst=F/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(P/name,dst)
gate=dict(status='ROOT_APPROVED_ONE_PAIRED_INTERNAL_ENGINEERING',time=now(),helper_sha256=sha(H/'run.py'),
    source_files={n:sha(F/n) for n in files},input_bindings=bindings,audit_bindings={n:sha(R/n) for n in audits},
    parent_recipe_hash=compact['parent_recipe_hash'],root_verified_fit_parent_row_excluded=True,root_verified_query_parent_excluded=True,
    worker_budget_gib=1.4,native_threads=1,preimport_minimum_gib=5.9,runtime_reserve_gib=5,total_logical_core_cap=20,
    arms=['parent0','unadapted12'],original_worker_fitcalls=4,max_optimizer_updates=48,max_training_VJPs=96,
    expected_optimizer_updates=24,expected_training_VJPs=48,expected_freshcold_states=8,locked_clock=12,clock_origin_sha256=sha(R/originrel),
    outer_labels_authorized=False,automatic_fit_retry=False,
    root_read_complete_scientific_source=True,root_read_minimal_runtime_diff=True,
    limits=['Global fit prep/labelcenter/teacher shared across episodes, not honest entire domain-OOF',
        'Firstorder detached-gradient average, not exact gradient of bilevel objective',
        'Source-only synthetic test not evidence of prediction benefit',
        'Canonical reuseddev1 fixed0/12 bookends; innerlabels metric only, no clock/stopselection; outertargetNaN',
        'Normal pair only; manualcold forbidden while sibling fit alive',
        'External immutable primitive paths disclosed and hashed, not portable competition artifact'])
put(H/'ROOT_GATE.json',gate)
spec=importlib.util.spec_from_file_location('_episodic_preflight',H/'run.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);module.gate()
put(R/'reviews/EPISODIC_FIXED12_ROOT_FREEZE_REVIEW.json',dict(status='ROOT_AND_PEER_SOURCE_NUMERIC_CONTRACT_PASS_FROZEN_PREFLIGHT_PASS',time=now(),
    source_sha256=sha(F/'main.py'),helper_sha256=sha(H/'run.py'),gate_sha256=sha(H/'ROOT_GATE.json'),source_files=gate['source_files'],
    independent_science_review_sha256=sha(science_peer),independent_runtime_review_sha256=sha(runtime_peer),
    actual_fits=0,generated_fits_this_wrapper=0,original_science_prior_generated_fits=4,parent_boundary_checks=4680,limits=gate['limits']))
free=psutil.virtual_memory().available/2**30;busy=psutil.cpu_percent(interval=.5)/100*psutil.cpu_count()
if free<6.4 or busy+1>20:
    put(R/'reviews/EPISODIC_FIXED12_LAUNCH_DEFERRED.json',dict(status='FROZEN_PREFLIGHT_RESOURCE_DEFERRED_NO_FIT',time=now(),free_gib=free,used_cores=busy));print('FROZEN_PREFLIGHT_RESOURCE_DEFERRED');sys.exit(0)
cmd=[sys.executable,'-X','utf8','-B',str(H/'run.py'),'--pair']
with (H/'PAIR_LAUNCH.log').open('x',encoding='utf-8') as log:
    child=subprocess.Popen(cmd,cwd=R,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));q=psutil.Process(child.pid)
    v=dict(status='LAUNCHED_ONE_LOCKED_EPISODIC12_REUSED_DEV1_PAIR',time=now(),pid=q.pid,create_time=q.create_time(),exe=q.exe(),cmdline=q.cmdline(),argv=cmd,
        source_sha256=sha(F/'main.py'),helper_sha256=sha(H/'run.py'),gate_sha256=sha(H/'ROOT_GATE.json'),output_directory=str(H),
        prelaunch_available_gib=free,prelaunch_used_cores=busy,outer_scored=False,automatic_fit_retry=False,new_official_gain=False)
    with receipt.open('x',encoding='utf-8') as out:json.dump(v,out,ensure_ascii=False,indent=2)
print(json.dumps(v,ensure_ascii=False))

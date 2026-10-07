"""Once-only root-read intermediate control replication, no query-selected prefix."""
from pathlib import Path
import json,hashlib,datetime,shutil,subprocess,sys,psutil
R=Path(__file__).resolve().parents[1];P=R/'model_dream/after_fishr_feedback';F=R/'model_dream/frozen_control12_92ccc48c3b83';H=F/'actual_engineering';receipt=R/'runtime/control12_ACTUAL_PROCESS.json'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
if F.exists() or receipt.exists():raise RuntimeError('Existing gate/launch; no duplicate fit')
assert sha(P/'main.py')=='5fdb225cf103cc1c63904cadee46043ef2104d440b251e8121b13f75728c7cff'
assert sha(P/'actual_engineering/run.py')=='92ccc48c3b8314171ca535023b8eb641bb6fc28591941bc5b499d369c79da37b'
assert sha(P/'science/control_base.py')=='63e27f9491dc09f53110b526f38a1e79092185b86ad256e404b90078f1ba7a6a'
manifest=read(P/'SOURCE_MANIFEST.json')
for n,h in manifest.items():assert sha(P/n)==h,n
proposal=read(P/'PROPOSAL.json');assert proposal['budget']['total_updates']==24 and proposal['dev1_clock_reselection'] is False
generated=read(P/'GENERATED_TEST_REPORT.json');assert generated['stdlib_groups']==4 and generated['persistence_groups']==3 and generated['actual_process_launches']==generated['official_target_decodes']==generated['numerical_fits']==0
origin=read(R/'reviews/FISHR_ROOT_ENGINEERING_RESULT_REVIEW.json');assert origin['arms']['detached']['selected_epoch']==12 and origin['arms']['aligned']['selected_epoch']==0
auditrel='model_dream/frozen_companion_fixed26_767640b47ce4/actual_engineering/DEV1_PARENT_BOUNDARY_AUDIT.json';auditorrel='model_dream/frozen_companion_fixed26_767640b47ce4/actual_engineering/audit_dev1_parent.py'
audit=read(R/auditrel);assert audit['check_count']==4680 and audit['failed']==[] and all(x['pass'] for x in audit['all_checks']) and audit['auditor_sha256']==sha(R/auditorrel)
inputs=['data/dataset.npz','data/protocol.json','data/parents_w07/dev1/predictions.npz','data/parents_w07/dev1/metadata.json','worker_template.py','service_objective/teacher_adapter.py'];input_bindings={n:sha(R/n) for n in inputs};assert audit['metadata_sha256']==input_bindings['data/parents_w07/dev1/metadata.json']
F.mkdir()
for n in [*manifest,'SOURCE_MANIFEST.json']:
 dest=F/n;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(P/n,dest)
gate=dict(status='ROOT_APPROVED_ONE_PAIRED_INTERNAL_ENGINEERING',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),helper_sha256=sha(H/'run.py'),source_files={n:sha(F/n) for n in [*manifest,'SOURCE_MANIFEST.json']},input_bindings=input_bindings,audit_bindings={n:sha(R/n) for n in (auditrel,auditorrel,'reviews/FISHR_ROOT_ENGINEERING_RESULT_REVIEW.json','reviews/FISHR_INDEPENDENT_SOURCE_REVIEW.json','reviews/FISHR_RUNTIME_V2_INDEPENDENT_REVIEW.json')},parent_recipe_hash=audit['parent_recipe_hash'],root_verified_fit_parent_row_excluded=True,root_verified_query_parent_excluded=True,budget=proposal['budget'],profile_gib=1.4,root_source_scope='Full wrapper50lines and complete dev0-to-dev1 helperdiff personally read; underlyingscience63e27/reservation94ed and resource/coldmodules byte-identical previously root/peer reviewed;4stdlib/3fakepersist bounded tests; actualworker/cold still evaluated separately',limits=['Not newarchitecture; existingcontrol replication on historically reuseddev1','Clock12 comesfrom observeddev0 only; dev1inner only terminal descriptive metric','4worker calls but only2nonzero fits24updates; parent0 calls no optimizer','No outer score/officialreward/newcandidate; no fitretry'])
put(H/'ROOT_GATE.json',gate)
review=dict(status='ROOT_READ_EXISTING_CONTROL_LOCKED12_DEV1_BOUNDARY_SOURCE_FROZEN',time=gate['time'],source_files=gate['source_files'],gate_sha256=sha(H/'ROOT_GATE.json'),parent_boundary_checks=4680,budget=proposal['budget'],root_review_scope=gate['root_source_scope'],limits=gate['limits']);put(R/'reviews/CONTROL12_ROOT_FREEZE_REVIEW.json',review)
free=psutil.virtual_memory().available/2**30;busy=psutil.cpu_percent(interval=.5)/100*psutil.cpu_count()
if free<6.4 or busy+1>20:raise RuntimeError('Frozen only, first1.4GiB actual admission deferred '+repr((free,busy)))
cmd=[str(Path(sys.executable).resolve()),'-X','utf8','-B',str(H/'run.py'),'--pair'];log=(H/'PAIR_LAUNCH.log').open('x',encoding='utf-8');child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),cwd=R);q=psutil.Process(child.pid)
v=dict(status='LAUNCHED_ONE_CONTROL12_FIXED_PREFIX_DEV1_REPLICATION_PAIR',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),pid=q.pid,create_time=q.create_time(),exe=q.exe(),cmdline=q.cmdline(),argv=cmd,source_sha256=sha(F/'main.py'),helper_sha256=sha(H/'run.py'),gate_sha256=sha(H/'ROOT_GATE.json'),output_directory=str(H),prelaunch_available_gib=free,prelaunch_used_cores=busy,outer_scored=False,automatic_fit_retry=False,new_official_gain=False)
with receipt.open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,ensure_ascii=False)
log.close();print(json.dumps(v,ensure_ascii=False))

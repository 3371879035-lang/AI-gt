"""One root-reviewed finite Iron pilot; no default fit retry or old source edits."""
from pathlib import Path
import json,hashlib,datetime,shutil,subprocess,sys,psutil
R=Path(__file__).resolve().parents[1];P=R/'model_dream/iron_frontier_after_time_depth';F=R/'model_dream/frozen_iron_lattice_5375cf9802dc';H=F/'actual_engineering';receipt=R/'runtime/iron_lattice_ACTUAL_PROCESS.json'
def read(p):return json.loads(p.read_text('utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
if F.exists() or receipt.exists():raise RuntimeError('Existing freeze/start record; no duplicate actualfit')
peerp=R/'reviews/IRON_LATTICE_RUNTIME_INDEPENDENT_REVIEW.json'
if not peerp.exists():print('RUNTIME_PEER_REVIEW_PENDING_NO_FIT');sys.exit(0)
peer=read(peerp)
if peer.get('sourceapproved') is not True or peer.get('blockers'):raise RuntimeError('Finite runtime peer not approved')
science=read(R/'reviews/IRON_PARENT_LATTICE_INDEPENDENT_SOURCE_REVIEW.json')
assert science['sourceapproved'] and not science['blockers'] and science['main_sha256']==sha(P/'main.py')=='358070b3906d71b7e70fe653f9d0fe147bb85a8aa724ea108f9d8c6638022f67'
assert sha(P/'actual_engineering/run.py')=='5375cf9802dcf4fb59eeb3fa84f2e8eda8c4722d38300f204f3e24c3568ba366'
manifest=read(P/'MANIFEST.json')['files']
for n,h in manifest.items():assert sha(P/n)==h,n
patch=read(P/'actual_engineering/ENGINEERING_PATCH_REPORT.json');assert patch['actual_fit_calls']==patch['actual_target_decodes']==patch['actual_process_launches']==0 and patch['science_unchanged']
assert patch['generated_contracts']==dict(reservation=14,persistence=3,monitor=11)
auditrel='reviews/LATENT_POOL_PARENT_ROOT_BOUNDARY_AUDIT.json';compactrel='reviews/LATENT_POOL_PARENT_ROOT_BOUNDARY_COMPACT.json';compact=read(R/compactrel)
assert compact['check_count']==4678 and not compact['failed'] and compact['complete_local_evidence_sha256']==sha(R/auditrel)
inputs=['data/dataset.npz','data/protocol.json','data/parents_w07/dev0/predictions.npz','data/parents_w07/dev0/metadata.json','worker_template.py','service_objective/teacher_adapter.py'];input_bindings={n:sha(R/n) for n in inputs}
assert compact['metadata_sha256']==input_bindings['data/parents_w07/dev0/metadata.json']
F.mkdir()
for n in [*manifest,'MANIFEST.json']:
 dest=F/n;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(P/n,dest)
t=datetime.datetime.now(datetime.timezone.utc).isoformat()
sg=dict(status='ROOT_APPROVED_IRON_LATTICE_SCIENCE_SOURCE',time=t,source_sha256=sha(H/'science/main.py'),root_read_complete_source_protocol=True,scientific_peer_sha256=sha(R/'reviews/IRON_PARENT_LATTICE_INDEPENDENT_SOURCE_REVIEW.json'),scope='One canonical reuseddev0 internal pair only; known LP certificate partialKKT+trustedstatus0, not complete independent dual certificate',outer_labels_authorized=False,automatic_fit_retry=False)
put(H/'ROOT_SOURCE_GATE.json',sg)
gate=dict(status='ROOT_APPROVED_ONE_PAIRED_INTERNAL_ENGINEERING',time=t,helper_sha256=sha(H/'run.py'),science_gate_sha256=sha(H/'ROOT_SOURCE_GATE.json'),source_files={n:sha(F/n) for n in [*manifest,'MANIFEST.json']},input_bindings=input_bindings,audit_bindings={n:sha(R/n) for n in [auditrel,compactrel,'reviews/IRON_PARENT_LATTICE_INDEPENDENT_SOURCE_REVIEW.json','reviews/IRON_LATTICE_RUNTIME_INDEPENDENT_REVIEW.json']},parent_recipe_hash=compact['parent_recipe_hash'],root_verified_fit_parent_row_excluded=True,root_verified_query_parent_excluded=True,budget=patch['budget'],root_review_scope='Root personally read full scientific source/protocol/generatednumeric19 and complete runtime diff/ownedmonitor/sourceplan/generated28. Same finite ancestor approved; independent science and runtime reviewed. Actual LP/8freshchild must still be evaluated.',limits=['Finite4calls4LPs; 0/1states not optimizer epoch scan','Canonicalfloat64 parent floor compatible, Time bitwisecopy','Primal/stationarity/complementarity reported not complete independent dual proof','Reuseddev0 inner only, outertargetsNaN, no officialreward/candidate','Unknown1.4GiB reserve, async exactown monitor, nativeLP45s cap, no automaticfitretry'])
put(H/'ROOT_GATE.json',gate)
review=dict(status='ROOT_READ_IRON_LATTICE_SOURCE_RUNTIME_FROZEN_FOR_FINITE_PILOT',time=t,source_files=gate['source_files'],gate_sha256=sha(H/'ROOT_GATE.json'),source_gate_sha256=sha(H/'ROOT_SOURCE_GATE.json'),parent_boundary_checks=4678,budget=patch['budget'],root_review_scope=gate['root_review_scope'],limits=gate['limits']);put(R/'reviews/IRON_LATTICE_ROOT_FREEZE_REVIEW.json',review)
free=psutil.virtual_memory().available/2**30;busy=psutil.cpu_percent(interval=.5)/100*psutil.cpu_count()
if free<6.4 or busy+1>20:raise RuntimeError('Frozen only; actualfirst1.4GiB admission deferred '+repr((free,busy)))
cmd=[str(Path(sys.executable).resolve()),'-X','utf8','-B',str(H/'run.py'),'--pair'];log=(H/'PAIR_LAUNCH.log').open('x',encoding='utf-8');child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),cwd=R);q=psutil.Process(child.pid)
v=dict(status='LAUNCHED_ONE_IRON_LATTICE_FINITE_INTERNAL_PAIR',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),pid=q.pid,create_time=q.create_time(),exe=q.exe(),cmdline=q.cmdline(),argv=cmd,source_sha256=sha(F/'main.py'),helper_sha256=sha(H/'run.py'),gate_sha256=sha(H/'ROOT_GATE.json'),output_directory=str(H),prelaunch_available_gib=free,prelaunch_used_cores=busy,outer_scored=False,automatic_fit_retry=False,new_official_gain=False)
with receipt.open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,ensure_ascii=False)
log.close();print(json.dumps(v,ensure_ascii=False))

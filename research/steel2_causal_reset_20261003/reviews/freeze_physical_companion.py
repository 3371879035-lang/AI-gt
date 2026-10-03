"""Root-read graph/runtime, independently reviewed, one finite internal pair."""
from pathlib import Path
import datetime,hashlib,json,shutil
R=Path(__file__).resolve().parents[1]
P=R/'model_dream/after_cross_moment_complete_feedback'
F=R/'model_dream/frozen_physical_companion_76c9c22153a6'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def put(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
peer_path=R/'reviews/PHYSICAL_COMPANION_INDEPENDENT_SOURCE_REVIEW.json'
if sha(peer_path)!='9c5fa0cc679079a502012bc364c90dc40a0bb8aaa54dcdc04d5917a7a660e236':raise RuntimeError('Unread peer revision')
peer=read(peer_path)
if peer['status']!='INDEPENDENT_PHYSICAL_COMPANION_SOURCE_REVIEW_PASS_NO_CONCRETE_SOURCE_BLOCKERS' or peer['blockers']!=[]:raise RuntimeError('Peer SOURCE blocker')
for rel,h in peer['bindings']['source_files'].items():
 if sha(P/rel)!=h:raise RuntimeError('Peer source drift '+rel)
for section in ('input_bindings','audit_bindings'):
 for rel,h in peer['bindings'][section].items():
  if sha(R/rel)!=h:raise RuntimeError('Dependency drift '+rel)
expected={'source.py':'7bf7ae2f2ef5db12611cf0f8a4f83891923f3c6c55fe06be18696db873de904a','adapter/main.py':'28deed47d36d0022e874a624e7ee317f2fa852705ee02ee06895bd0c81e58b68','adapter/run.py':'76c9c22153a668aef9620e3cc7769d8a90b3d2a12a6d052348250a4383e89425'}
for rel,h in expected.items():
 if sha(P/rel)!=h:raise RuntimeError('Root source revision drift '+rel)
manifest=read(P/'MANIFEST.json')
for v in manifest['files']:
 if sha(P/v['path'])!=v['sha256']:raise RuntimeError('Manifest drift '+v['path'])
history=read(P/'HISTORY_BINDINGS.json')['bindings']
for v in history:
 if sha(v['path'])!=v['sha256']:raise RuntimeError('Historical binding drift '+v['path'])
protocol=read(P/'PROTOCOL.json');generated=read(P/'adapter/GENERATED_REPORT.json');static=read(P/'adapter/ENGINEERING_SOURCE_REPORT.json');real=read(P/'adapter/EXECUTION_MUTEX_REAL_REPORT.json')
assert protocol['arms']==['detached_companion','shared_companion']
assert protocol['budget']==dict(fit_calls=4,max_epochs=720,optimizer_updates=23040,extra_first_minibatch_VJPs=1440,total_backward_VJP_cap=24480)
assert generated['count']==49 and generated['official_target_decodes']==generated['checkpoint_loads']==0
assert all(static['static'].values()) and static['source_files']['run.py']==expected['adapter/run.py']
assert real['count']==5 and real['fits']==real['model_loads']==real['official_data_decodes']==real['training_launches']==0
for rel,h in real['evidence'].items():
 if sha(Path(real['test_root'])/rel)!=h:raise RuntimeError('Real stdlib primitive receipt drift '+rel)
compact=read(R/'reviews/LATENT_POOL_PARENT_ROOT_BOUNDARY_COMPACT.json')
assert compact['check_count']==4678 and compact['failed']==[]
names=list(peer['bindings']['source_files'])+['ACTUAL_FEEDBACK_ABSORPTION.json']
if F.exists():raise RuntimeError('Existing frozen source; do not overwrite or launch again')
F.mkdir()
for rel in names:
 target=F/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(P/rel,target)
gate=dict(status='ROOT_APPROVED_ONE_PAIRED_INTERNAL_ENGINEERING',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),helper_sha256=sha(F/'adapter/run.py'),source_files={n:sha(F/n) for n in names},input_bindings=peer['bindings']['input_bindings'],audit_bindings=peer['bindings']['audit_bindings'],independent_review_sha256=sha(peer_path),parent_recipe_hash=compact['parent_recipe_hash'],root_verified_fit_parent_row_excluded=True,root_verified_query_parent_excluded=True,approved_entrypoint='--pair; parallel --fit-arm exits before sequential --resume-cold; legacy --arm not approved for concurrent scheduling',budget=protocol['budget'],scientific_scope='One reused dev0 internal pair; no outer score or official reward',limitations=['Fixed label reversal is a reliance probe and can move own labels into unmasked slots; not an honest support-label accuracy experiment','Raw companion can conflict with residual output and joint clipping; not a unique root cause intervention','Teacher size/membership/calibration/preprocessing shift remains; normalizers supervised global, not pipeline LOO','Generated contracts49 and real stdlib primitive5 do not certify actual4fit/cold success','Numeric cold files, support labels, actual weights, gradient vectors and row predictions private'])
put(F/'adapter/ROOT_GATE.json',gate)
review=dict(status='ROOT_AND_PEER_READ_SOURCE_FROZEN_NOT_LAUNCHED',time=gate['time'],frozen_directory=str(F.relative_to(R)),source_files=gate['source_files'],root_gate_sha256=sha(F/'adapter/ROOT_GATE.json'),independent_review_sha256=sha(peer_path),root_read_complete_graph_runtime_generated_source_and_real_mutex_tests=True,manifest_verified_files=len(manifest['files']),history_verified_files=len(history),generated_contracts=49,real_stdlib_primitive_contracts=5,actual_official_fits=0,actual_model_cold_loads=0,scientific_scope=gate['scientific_scope'],approved_entrypoint=gate['approved_entrypoint'],limitations=gate['limitations'])
put(R/'reviews/PHYSICAL_COMPANION_ROOT_FREEZE_REVIEW.json',review)
print(json.dumps(dict(status=review['status'],frozen=str(F),history=len(history),root_gate_sha256=review['root_gate_sha256']),ensure_ascii=False))

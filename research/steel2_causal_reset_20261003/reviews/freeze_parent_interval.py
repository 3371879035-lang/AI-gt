"""Root/peer-read model-owned objective, independently freeze one internal pilot."""
from pathlib import Path
import datetime,hashlib,json,shutil
R=Path(__file__).resolve().parents[1];P=R/'model_dream/parallel_independent_frontier_20261003';F=R/'model_dream/frozen_parent_interval_cd1ee4848593'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def put(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
peer_path=R/'reviews/PARENT_INTERVAL_INDEPENDENT_SOURCE_REVIEW.json'
if sha(peer_path)!='aa0b3360e4bf7a301504463a0de34844b43e3d082292655f43264e45d6b502a2':raise RuntimeError('Unread independent revision')
peer=read(peer_path)
if peer['sourceapproved'] is not True or peer['blockers']!=[]:raise RuntimeError('Peer blockers')
for rel,h in peer['source_hashes'].items():
 if sha(P/rel)!=h:raise RuntimeError('Peer source drift '+rel)
manifest=read(P/'MANIFEST.json')
for rel,h in manifest['files'].items():
 if sha(P/rel)!=h:raise RuntimeError('Manifest drift '+rel)
history=read(P/'HISTORY_BINDINGS.json');exceptions=[]
for item in history['files']:
 actual=sha(item['path'])
 if actual!=item['sha256']:
  if Path(item['path']).resolve()!=(R/'RESEARCH_PLAN.json').resolve():raise RuntimeError('Historical source/result drift '+item['path'])
  exceptions.append(dict(path='RESEARCH_PLAN.json',historical_sha256=item['sha256'],current_sha256=actual,reason='Root mutable live research plan updated after model history read; not science/fit input',historical_bytes_binding_preserved=True))
proposal=read(P/'PROPOSAL.json')
for rel,h in proposal['input_bindings'].items():
 if sha(R/rel)!=h:raise RuntimeError('Input drift '+rel)
assert proposal['arms']==['nominal','interval'] and proposal['budget']['worker_fits']==4 and proposal['budget']['optimizer_updates_total_max']==5120
assert sha(P/'main.py')=='c101221ebff4a32026cc5394d081620dcede87b620c535f95e6bddf9cadd0a49'
assert sha(P/'actual_engineering/run.py')=='cd1ee484859335fcefb0f96fa6209601789e3a2481413f503fdeb3f12f3ff8df'
compact=read(R/'reviews/LATENT_POOL_PARENT_ROOT_BOUNDARY_COMPACT.json');assert compact['check_count']==4678 and compact['failed']==[]
names=['main.py','PROPOSAL.json','MODEL_DECISION.md','PROTOCOL.md','HISTORY_BINDINGS.json','GENERATED_TEST_REPORT.json','SYNTHETIC_REPORT.json','SOURCE_REVIEW.json','MANIFEST.json','test_generated.py','test_tensor_contracts.py','actual_engineering/run.py','actual_engineering/resource_guard.py','actual_engineering/cold_attempts.py','actual_engineering/execution_mutex.py','actual_engineering/ANCESTRY_BINDINGS.json','actual_engineering/GENERATED_REPLAY_REPORT.json','actual_engineering/test_generated_replay.py']
if F.exists():raise RuntimeError('Existing snapshot; no overwrite/refit')
F.mkdir()
for rel in names:
 target=F/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(P/rel,target)
audits=['reviews/LATENT_POOL_PARENT_ROOT_BOUNDARY_AUDIT.json','reviews/LATENT_POOL_PARENT_ROOT_BOUNDARY_COMPACT.json','reviews/LATENT_POOL_RUNTIME_V3_INDEPENDENT_REVIEW.json','reviews/PARENT_WORLD_DIAGNOSTIC_ROOT_RESULT_REVIEW.json']
gate=dict(status='ROOT_APPROVED_ONE_PAIRED_INTERNAL_ENGINEERING',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),helper_sha256=sha(F/'actual_engineering/run.py'),source_files={n:sha(F/n) for n in names},input_bindings=proposal['input_bindings'],audit_bindings={n:sha(R/n) for n in audits},parent_recipe_hash=compact['parent_recipe_hash'],root_verified_fit_parent_row_excluded=True,root_verified_query_parent_excluded=True,independent_review_sha256=sha(peer_path),historical_mutable_exceptions=exceptions,budget=dict(fit_calls=4,max_epochs_per_fit=128,total_max_epochs=512,total_optimizer_updates=5120,selection_stale_patience=32,no_automatic_fit_retry=True),scientific_scope='One reused dev0 internal matched nominal versus1percent interval objective; no outer score or official reward',limits=['Fixed1percent interval is a prior, not calibrated confidence or parent-world mechanism reproduction','Affine parent calibration alone is old; this pilot isolates explicit aggregate-channel endpoint physicalworstL1','Zero head suppresses initial body gradients; actual head/body/slope motion required','Eight actual cold states needed; concurrent --arm cold can safely defer and only zero-fit resume allowed','One live RESEARCH_PLAN binding drift retained, not falsely counted as current immutable source','Actual weights, rows, prediction packs and gradient vectors private'])
put(F/'actual_engineering/ROOT_GATE.json',gate)
review=dict(status='ROOT_AND_INDEPENDENT_SOURCE_READ_FROZEN_NOT_LAUNCHED',time=gate['time'],frozen_directory=str(F.relative_to(R)),source_files=gate['source_files'],root_gate_sha256=sha(F/'actual_engineering/ROOT_GATE.json'),independent_review_sha256=sha(peer_path),historical_mutable_exceptions=exceptions,manifest_current_files=len(manifest['files']),history_total=len(history['files']),root_read_full_source_helper_protocol_tests=True,actual_fit_calls=0,actual_cold_checks=0,scientific_scope=gate['scientific_scope'],limits=gate['limits'])
put(R/'reviews/PARENT_INTERVAL_ROOT_FREEZE_REVIEW.json',review)
print(json.dumps(dict(status=review['status'],directory=str(F),gate_sha256=review['root_gate_sha256']),ensure_ascii=False))

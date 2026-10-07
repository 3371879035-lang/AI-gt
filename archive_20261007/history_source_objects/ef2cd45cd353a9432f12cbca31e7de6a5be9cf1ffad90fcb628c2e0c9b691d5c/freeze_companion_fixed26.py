"""Freeze root/peer-read finite dev1 replication, no target/model IO or fits."""
from pathlib import Path
import json,hashlib,datetime,shutil
R=Path(__file__).resolve().parents[1];P=R/'model_dream/after_physical_companion_progress';F=R/'model_dream/frozen_companion_fixed26_767640b47ce4'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
peerpath=R/'reviews/PHYSICAL_COMPANION_FIXED26_RUNTIME_FINAL_INDEPENDENT_REVIEW.json';peer=read(peerpath)
if peer.get('sourceapproved') is not True or peer.get('blockers'):raise RuntimeError('Final independent source not approved')
assert sha(P/'actual_engineering/run.py')=='767640b47ce4308cf29ccc0d72dc6f00c50d3232d8e3ec18919b76034294242d'
assert sha(P/'actual_engineering/audit_dev1_parent.py')=='54769a812da3f0b262da8c270d6603c1e34f4b4843327ce1cfdf896eb233708b'
assert sha(P/'main.py')=='207dc1349593c9c599cc0bf937402d23477ba5dd1a93a458d371661b53f8570e'
assert sha(P/'source.py')=='7bf7ae2f2ef5db12611cf0f8a4f83891923f3c6c55fe06be18696db873de904a'
assert sha(P/'adapter/main.py')=='28deed47d36d0022e874a624e7ee317f2fa852705ee02ee06895bd0c81e58b68'
manifest=read(P/'MANIFEST.json')
for rel,h in manifest['files'].items():assert sha(P/rel)==h,rel
proposal=read(P/'PROPOSAL.json')
for rel,h in proposal['input_bindings'].items():assert sha(R/rel)==h,rel
audit=read(P/'actual_engineering/DEV1_PARENT_BOUNDARY_AUDIT.json')
assert audit['status']=='ROOT_METADATA_BOUNDARY_VERIFIED' and audit['check_count']==4680 and not audit['failed']
assert len(audit['all_checks'])==4680 and all(x['pass'] for x in audit['all_checks'])
assert audit['metadata_sha256']==proposal['input_bindings']['data/parents_w07/dev1/metadata.json'] and audit['auditor_sha256']==sha(P/'actual_engineering/audit_dev1_parent.py')
assert sha(P/'ENGINEERING_PATCH_HISTORY/V2_dev1_count_failure/DEV1_PARENT_BOUNDARY_AUDIT.json')=='4c92650e1c7b6cd2d761f2aa63d98681defb42e3c16c80773c347260dcb636a6'
generated=read(P/'actual_engineering/GENERATED_REPORT.json');assert len(generated['groups'])==12 and generated['actual_process_launches']==generated['official_fits']==generated['target_decodes']==0
profile=R/'reviews/PHYSICAL_COMPANION_MEASURED_RESOURCE_PROFILE_V3.json';assert sha(profile)=='115dd0650c6346a6bc189094c30afc7c7327c6f2e3789be2acc1cb00ab818a5d'
if F.exists():raise RuntimeError('Existing frozen source, no duplicate fit')
F.mkdir()
names=list(manifest['files'])+['MANIFEST.json','actual_engineering/DEV1_PARENT_BOUNDARY_AUDIT.json']
for rel in names:
 dest=F/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(P/rel,dest)
auditrel=str((F/'actual_engineering/DEV1_PARENT_BOUNDARY_AUDIT.json').relative_to(R)).replace('\\','/')
gate=dict(status='ROOT_APPROVED_ONE_PAIRED_INTERNAL_ENGINEERING',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),helper_sha256=sha(F/'actual_engineering/run.py'),source_files={n:sha(F/n) for n in names},input_bindings=proposal['input_bindings'],audit_bindings={auditrel:sha(F/'actual_engineering/DEV1_PARENT_BOUNDARY_AUDIT.json'),'reviews/PHYSICAL_COMPANION_MEASURED_RESOURCE_PROFILE_V3.json':sha(profile),'reviews/PHYSICAL_COMPANION_FIXED26_RUNTIME_FINAL_INDEPENDENT_REVIEW.json':sha(peerpath)},parent_recipe_hash=audit['parent_recipe_hash'],root_verified_fit_parent_row_excluded=True,root_verified_query_parent_excluded=True,budget=proposal['budget'],approved_entrypoint='--pair; nonce-reserved --fit-arm; all fits exit before serial zero-fit --resume-cold',scope='Fixed26 companion mechanism replication on historically reuseddev1; no outer score or official reward',limits=['26 clock borrowed from exposeddev0; no independentholdout or checkpoint search','Dev1 metadata boundary4680/source consistency, not new regeneration of every parentweight','Measured.7GiB profile has finite >30percent margin, not continuous RSS guarantee','Generated12 contracts not actual concurrency/cold proof','Old engineering count failure preserved; science unchanged; no fit retry'])
put(F/'actual_engineering/ROOT_GATE.json',gate)
compact=dict(status='ROOT_PEER_SOURCE_AND_DEV1_METADATA_VERIFIED_FROZEN_NOT_LAUNCHED',time=gate['time'],frozen_directory=str(F.relative_to(R)),root_gate_sha256=sha(F/'actual_engineering/ROOT_GATE.json'),source_files=gate['source_files'],independent_review_sha256=sha(peerpath),metadata_auditor_sha256=audit['auditor_sha256'],metadata_sha256=audit['metadata_sha256'],parent_boundary_checks=4680,parent_boundary_failed=[],canonical_rows={'selection_fit':1101,'inner':276,'refit':1377,'outerX':688},actual_fits=0,actual_cold=0,profile_sha256=sha(profile),profile_gib=.7,budget=proposal['budget'],scope=gate['scope'],limits=gate['limits'])
put(R/'reviews/PHYSICAL_COMPANION_FIXED26_ROOT_FREEZE_REVIEW.json',compact);print(json.dumps(dict(status=compact['status'],frozen=str(F),gate_sha256=compact['root_gate_sha256']),ensure_ascii=False))

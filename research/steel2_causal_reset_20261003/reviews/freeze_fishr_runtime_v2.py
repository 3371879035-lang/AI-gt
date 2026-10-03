"""Freeze root-read Fishr science and reviewed finite runner, no targets or fits."""
from pathlib import Path
import json,hashlib,datetime,shutil
R=Path(__file__).resolve().parents[1];P=R/'model_dream/after_parent_interval_feedback';F=R/'model_dream/frozen_fishr_77115b2b12ff'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
peerpaths=[R/'reviews/FISHR_INDEPENDENT_SOURCE_REVIEW.json',R/'reviews/FISHR_RUNTIME_V2_INDEPENDENT_REVIEW.json'];science,peer=map(read,peerpaths)
assert science['scientific_sourceapproved'] and peer['sourceapproved'] and peer['blockers']==[]
assert sha(P/'main.py')=='63e27f9491dc09f53110b526f38a1e79092185b86ad256e404b90078f1ba7a6a'
assert sha(P/'runtime_v2/run.py')=='77115b2b12ff00ad3c78206cc101e3d7d66c1114400ef4f70d9acd4d4421624c'
assert sha(P/'runtime_v2/reservations.py')=='94ed960c862aaf5a5c57b4d5c1665e41134b5eb5cec298ddfbd50458c1ca7a07'
original=read(P/'SOURCE_MANIFEST.json');original=original.get('files',original)
runtime=read(P/'runtime_v2/MANIFEST.json');names={**original,**{'runtime_v2/'+n:h for n,h in runtime.items()}}
for rel,h in names.items():assert sha(P/rel)==h,rel
assert sha(P/'main.py')==sha(P/'runtime_v2/science/main.py')
for path,h in read(P/'runtime_v2/ANCESTRY_BINDINGS.json').items():assert sha(Path(path))==h,path
generated=read(P/'runtime_v2/GENERATED_REPORT.json');assert len(generated['groups'])==14 and generated['official_fits']==generated['actual_process_launches']==generated['numeric_imports']==generated['target_decodes']==0
replay=read(P/'runtime_v2/GENERATED_REPLAY_REPORT.json');assert len(replay['groups'])==3 and replay['actual_fits']==replay['process_launches']==0
proposal=read(P/'PROPOSAL.json');assert proposal['budget']['max_total_updates']==512 and proposal['budget']['max_epochs_each']==128
compact=read(R/'reviews/LATENT_POOL_PARENT_ROOT_BOUNDARY_COMPACT.json');assert compact['status']=='ROOT_METADATA_BOUNDARY_VERIFIED' and compact['check_count']==4678 and compact['failed']==[]
inputs=['data/dataset.npz','data/protocol.json','data/parents_w07/dev0/predictions.npz','data/parents_w07/dev0/metadata.json','worker_template.py','service_objective/teacher_adapter.py'];input_bindings={n:sha(R/n) for n in inputs}
assert compact['metadata_sha256']==input_bindings['data/parents_w07/dev0/metadata.json'] and compact['complete_local_evidence_sha256']==sha(R/'reviews/LATENT_POOL_PARENT_ROOT_BOUNDARY_AUDIT.json')
audits=['reviews/LATENT_POOL_PARENT_ROOT_BOUNDARY_AUDIT.json','reviews/LATENT_POOL_PARENT_ROOT_BOUNDARY_COMPACT.json','reviews/LATENT_POOL_RUNTIME_V3_INDEPENDENT_REVIEW.json','reviews/PARENT_WORLD_DIAGNOSTIC_ROOT_RESULT_REVIEW.json','reviews/PARENT_INTERVAL_ROOT_ENGINEERING_RESULT_REVIEW.json','reviews/FISHR_INDEPENDENT_SOURCE_REVIEW.json','reviews/FISHR_RUNTIME_V2_INDEPENDENT_REVIEW.json']
if F.exists():raise RuntimeError('Existing frozen science; no duplicate fits')
F.mkdir()
for rel in [*names,'SOURCE_MANIFEST.json','runtime_v2/MANIFEST.json']:
 dest=F/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(P/rel,dest)
gate=dict(status='ROOT_APPROVED_ONE_PAIRED_INTERNAL_ENGINEERING',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),helper_sha256=sha(F/'runtime_v2/run.py'),source_files={n:sha(F/n) for n in [*names,'SOURCE_MANIFEST.json','runtime_v2/MANIFEST.json']},input_bindings=input_bindings,audit_bindings={n:sha(R/n) for n in audits},parent_recipe_hash=compact['parent_recipe_hash'],root_verified_fit_parent_row_excluded=True,root_verified_query_parent_excluded=True,budget=proposal['budget'],profile_gib=1.4,approved_entrypoint='--pair; nonce-owned fit-arm; all fits exit before serial zero-fit eight cold states',scope='Finite autonomous Fishr-inspired regression pilot: aligned vsdetached sharedgradientvariance; historically reuseddev0 inner only; ownrefit parent boundary',limits=['Unknown graph1.4GiB conservative default until own actual memory evidence','Domain gradientvariance reduction and representationcollapse are not generalization','No outer/officialscore, candidate or fullauthorreproduction','Current fit spout domains not independent worlds; repeateddev no newholdout','Generatedcontracts prove engineering scope only; exact actualworker/cold must still be checked'])
put(F/'runtime_v2/ROOT_GATE.json',gate)
review=dict(status='ROOT_SCIENCE_AND_FINITE_RUNTIME_PEER_VERIFIED_FROZEN_NOT_LAUNCHED',time=gate['time'],frozen=str(F.relative_to(R)),gate_sha256=sha(F/'runtime_v2/ROOT_GATE.json'),source_files=gate['source_files'],peer_bindings={str(p.relative_to(R)):sha(p) for p in peerpaths},parent_boundary_checks=4678,budget=proposal['budget'],profile_gib=1.4,actual_fits=0,actual_cold=0,limits=gate['limits']);put(R/'reviews/FISHR_RUNTIME_V2_ROOT_FREEZE_REVIEW.json',review)
print(json.dumps(dict(status=review['status'],frozen=str(F),gate_sha256=review['gate_sha256']),ensure_ascii=False))

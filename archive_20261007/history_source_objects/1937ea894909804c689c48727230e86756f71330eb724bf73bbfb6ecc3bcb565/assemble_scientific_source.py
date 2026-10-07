"""Assemble approved source FREEZE and fail-closed native contract/config drafts.

No process/SSH/Torch/data-array loading. Metric binding paths stay local; source
FREEZE authorizes only the reviewed study and cannot itself launch a controller.
"""
from pathlib import Path,PurePosixPath
from datetime import datetime,timezone
import hashlib,json,uuid
HERE=Path(__file__).resolve().parent;BASE=HERE.parent
TASK=Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
SCOPES=tuple('repeat_f%d_inner'%i for i in range(3))
REMOTE=PurePosixPath('/home/ubuntu/ai_gt_gpu_20261003/feature_contrastive_v1_research_v1')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,v):
 assert not p.exists()
 p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');return ref(p)

assembly=HERE/'stage_capsules_source_v1/CAPSULE_ASSEMBLY.json';a=read(assembly)
assert sha(assembly)=='29d5fdc86a18b2f5c7fb268d813053e4ffe4b8bb27b5259047e0b57a5ccd6cd4'
review=HERE/'ROOT_SOURCE_REVIEW_v1.json';r=read(review)
assert sha(review)=='59f10f5ad589a1afe7f812b857d9dd669dc292075b6daf853548a6a39d6df536'
cuda=HERE/'ROOT_ACTUAL_CUDA_ENGINEERING_GATE.json';g=read(cuda)
assert sha(cuda)=='6971e06708f1279502377a4d2aab03b514eb9377bd60de989028198688a9723f' and g['passed']
assert r['passed'] and r['research_launch_authorized'] and r['source_hashes']==a['source_hashes']==g['source_hashes']
assert g['actual_CUDA_engineering_updates']==28 and g['actual_scientific_updates']==0
assert digest(a['source_hashes'])==a['source_bundle_sha256']
environment=HERE/'ENVIRONMENT_CONTRACT.json';assert sha(environment)==r['study_binding']['environment_sha256']
capsules={};scopes={};uploads=[]
for scope in SCOPES:
 capsules[scope]={}
 for stage in ('ssl','head'):
  item=a['stages'][scope+'__'+stage]
  local=Path(item['path']);manifest=local/'CAPSULE.json';assert sha(manifest)==item['manifest_sha256']
  remote=str(REMOTE/'stage_capsules'/scope/stage)
  capsules[scope][stage]=dict(path=remote,manifest_sha256=item['manifest_sha256'])
  for p in sorted(local.iterdir()):
   assert p.is_file() and not p.is_symlink()
   uploads.append(dict(local=str(p),remote=remote+'/'+p.name,sha256=sha(p),stage=stage,scope=scope))
 scopes[scope]=a['stages'][scope+'__head']['scope_binding']
assert scopes==r['scopes']
seeds={scope:20261003+i for i,scope in enumerate(SCOPES)}
out=HERE/'scientific_freeze_v1';assert not out.exists();out.mkdir()
remote_env=dict(path=str(REMOTE/'ENVIRONMENT_CONTRACT.json'),sha256=sha(environment))
freeze=dict(schema='feature_stage_source_freeze_v1',status='valid',simulation_only=False,
 study_binding=r['study_binding'],source_hashes=a['source_hashes'],scopes=scopes,seeds=seeds,
 stage_capsules=capsules,environment_contract=remote_env,root_source_review=dict(path=str(REMOTE/'ROOT_SOURCE_REVIEW_v1.json'),sha256=sha(review)),
 max_workers=8,threads_per_worker=2,initial_SSL_target=6000,initial_head_target=6000,
 initial_admitted_SSL_updates=36000,initial_admitted_head_updates=72000,
 conditional_head_targets=[12000,20000],primary_gate_required_for_deeper=True,
 query_truth_in_workers=False,official_reward=False,independent_model_proposal_sha256=a['proposal_sha256'])
freeze_ref=write(out/'FREEZE.json',freeze);study=dict(freeze['study_binding'],freeze_sha256=freeze_ref['sha256'])
old_metric=TASK/'model_dream_cycle_v1/METRIC_BINDINGS.json';old=read(old_metric)
assert old['schema']=='local_own_inner_metric_bindings_v1' and set(old['scopes'])==set(SCOPES)
private=dict(schema='feature_local_metric_only_bindings_v1',simulation_only=False,scopes={})
for scope in SCOPES:
 record=old['scopes'][scope];path=Path(record['path'])
 assert path.parent==TASK/'metric_only' and path.name==scope+'.npz' and path.is_file()
 private['scopes'][scope]=dict(path=record['path'],sha256=record['sha256'],ordered_query_ids_sha256=scopes[scope]['ordered_query_ids_sha256'])
private_ref=write(out/'LOCAL_ONLY_METRIC_BINDINGS.json',private)
controllers={name:sha(BASE/'controller_v1'/name) for name in ('stage_controller.py','control_schema.py','local_scorer.py')}
native={name:sha(BASE/'controller_v1'/name) for name in ('native_transport.py','runtime_adapter.py')}
t2=HERE/'root_T2_references_v1/T2_REFERENCE_BINDINGS.json';refs=HERE/'root_T2_references_v1/REFERENCE_RECORDS.json'
runtime_dir=BASE/'controller_v1'/('runtime_research_'+uuid.uuid4().hex)
admission_path=out/'ROOT_LIVE_ADMISSION.json'
contract=dict(schema='feature_stage_study_contract_v1',simulation_only=False,study_binding=study,scopes=scopes,seeds=seeds,
 max_workers=8,threads_per_worker=2,SSL_target=6000,head_targets=[6000,12000,20000],
 policy_source_sha256=a['proposal_sha256'],policy_source_kind='frozen_independent_model_selected_proposal_and_prospective_gate',
 policy_source_local_path=str(BASE/'MODEL_SELECTED_NEXT_MECHANISM_PROPOSAL.json'),
 local_scorer_source_sha256=controllers['local_scorer.py'],runtime_output_root=str(REMOTE/'outputs'),
 environment_contract=remote_env,stage_capsules=capsules,T2_reference_bindings=read(t2),
 root_live_admission=dict(path=str(admission_path),sha256=None),
 draft_not_admitted=True,unknown_scores_must_be_null=True)
contract_ref=write(out/'STUDY_CONTRACT_DRAFT.json',contract)
config=dict(schema='feature_native_runtime_config_v1',simulation_only=False,contract=contract_ref,
 source_hashes=controllers,native_source_hashes=native,run_directory=str(runtime_dir),allowed_workspace=str(TASK.parent.parent),
 transport=dict(remote_root=str(REMOTE),remote_freeze=str(REMOTE/'FREEZE.json'),
  remote_python='/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python',device='cuda:0',task_transport_sha256=sha(TASK/'remote.py')),
 reference_records=ref(refs),private_metric_bindings=private_ref,minimum_free_RAM_bytes=1073741824,
 draft_not_admitted=True)
config_ref=write(out/'RUNTIME_CONFIG_DRAFT.json',config)
for local,remote in [(environment,REMOTE/'ENVIRONMENT_CONTRACT.json'),(review,REMOTE/'ROOT_SOURCE_REVIEW_v1.json'),(out/'FREEZE.json',REMOTE/'FREEZE.json')]:
 uploads.append(dict(local=str(local),remote=str(remote),sha256=sha(local),stage='metadata'))
delivery=dict(schema='feature_scientific_source_freeze_delivery_v1',at_utc=datetime.now(timezone.utc).isoformat(),
 source_freeze=freeze_ref,study_binding=study,approved_source_review=ref(review),actual_CUDA_gate=ref(cuda),
 stage_capsule_assembly=ref(assembly),environment_contract=ref(environment),remote_root=str(REMOTE),
 remote_upload_plan=uploads,local_only_metric_bindings=private_ref,original_metric_metadata=ref(old_metric),
 no_metric_array_or_target_file_read=True,local_only_reference_records=ref(refs),
 study_contract_draft=contract_ref,runtime_config_draft=config_ref,
 controller_source_hashes=controllers,native_source_hashes_at_draft=native,
 native_hashes_final_review_pending=True,root_native_live_admission_required=True,
 scientific_updates=0,remote_source_uploaded=False,scientific_native_launched=False,
 plan_scope='Only new own phase. No completed controller restart, no automatic scientific or competition launch.',
 source_assembler_sha256=sha(__file__))
result=write(out/'SCIENTIFIC_SOURCE_DELIVERY.json',delivery)
print(json.dumps(dict(delivery=result,source_freeze=freeze_ref,study_binding=study),ensure_ascii=False))

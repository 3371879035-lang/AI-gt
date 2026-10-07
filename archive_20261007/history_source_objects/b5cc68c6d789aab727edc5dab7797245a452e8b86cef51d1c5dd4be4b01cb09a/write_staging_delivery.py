"""Bind completed sources, physical packets and actual gates; no live authority."""
from pathlib import Path
import hashlib,json
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent;BASE=HERE.parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def reference(p):return dict(path=str(p),sha256=sha(p))
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
assembly=HERE/'stage_capsules_source_v1/CAPSULE_ASSEMBLY.json'
cpu=HERE/'cpu_worker_cli_v1/CPU_WORKER_CLI_GATE.json'
assert sha(assembly)=='29d5fdc86a18b2f5c7fb268d813053e4ffe4b8bb27b5259047e0b57a5ccd6cd4'
assert sha(cpu)=='c6e9638a408b4ef57e5480ddd7326caecdde70b679241c8a714f33ef561325a3'
stages=read(assembly);gate=read(cpu)
assert gate['passed'] and gate['source_hashes']==stages['source_hashes']
assert gate['actual_optimizer_updates']==gate['actual_backward_calls']==14 and gate['actual_research_updates']==0
for k,v in stages['source_hashes'].items():
 p=BASE/'controller_v1/control_schema.py' if k=='control_schema.py' else HERE/k
 assert sha(p)==v
result=dict(schema='feature_production_staging_delivery_v1',at_utc=datetime.now(timezone.utc).isoformat(),
 status='actual_CPU_worker_gate_and_stage_capsules_ready_for_root_bounded_CUDA',
 proposal=reference(BASE/'MODEL_SELECTED_NEXT_MECHANISM_PROPOSAL.json'),
 primary_review=reference(BASE/'PRIMARY_SOURCE_REVIEW.json'),homology_review=reference(BASE/'HOMOLOGY_REVIEW.json'),
 primitive_CPU_gate=reference(BASE/'CPU_ENGINEERING_GATE.json'),
 raw_coordinate_amendment=reference(HERE/'RAW_COORDINATE_AMENDMENT.json'),raw_packet_gate=reference(HERE/'RAW_PACKET_GATE.json'),
 actual_remote_environment=reference(HERE/'ACTUAL_REMOTE_ENVIRONMENT.json'),
 environment_contract=reference(HERE/'ENVIRONMENT_CONTRACT.json'),
 environment_contract_provenance=reference(HERE/'ENVIRONMENT_CONTRACT_PROVENANCE.json'),
 stage_capsule_assembly=reference(assembly),source_hashes=stages['source_hashes'],source_bundle_sha256=stages['source_bundle_sha256'],
 actual_CPU_worker_gate=reference(cpu),controller_static_review=reference(BASE/'controller_v1/ROOT_CONTROLLER_STATIC_REVIEW.json'),
 controller_synthetic_gate=reference(BASE/'controller_v1/CONTROLLER_SYNTHETIC_ENGINEERING_GATE.json'),
 actual_sameFIT_T2_reference_delivery=reference(HERE/'root_T2_references_v1/ROOT_REFERENCE_DELIVERY.json'),
 completed_engineering_counts=dict(primitive_CPU_updates=76,production_CPU_updates=14,production_CPU_saved_process_audits=8,production_CPU_saved_points=22,
  source_capsule_assembler_updates=0),
 actual_FIT_CUDA_gate=None,scientific_updates=0,scientific_launch=False,scientific_freeze_created=False,
 pending=['root bounded actualFIT CUDA compatibility/fresh saved replay','native runtime adapter bounded gate',
  'root independent final source/environment/packet/runtime freeze and scientific admission'],
 worker_CLI='python -X utf8 -B CAPSULE/research_worker.py --intent ABS --intent-sha FILESHA --freeze ABS --freeze-sha FILESHA --device cuda:0',
 audit_CLI='python -X utf8 -B CAPSULE/saved_audit.py --request ABS --request-sha FILESHA --freeze ABS --freeze-sha FILESHA --device cuda:0',
 scientific_authority_note='Stage_engine ceiling20000 is not admission. All twelve head6000 audits and actual feedback precede group continuation. SSL has no FIT targets/query features, and every worker/audit lacks query truth.')
p=HERE/'PRODUCTION_STAGING_DELIVERY.json';assert not p.exists()
p.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
print(json.dumps(reference(p),ensure_ascii=False))

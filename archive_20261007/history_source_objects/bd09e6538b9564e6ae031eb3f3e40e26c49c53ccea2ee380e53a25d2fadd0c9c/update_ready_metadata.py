"""Update task mutable supervision from the exact ready diagnostic proof."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,uuid
HERE=Path(__file__).resolve().parent
TASK=Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
OLD=TASK/'model_dream_cycle_v1';DIAG=OLD/'diagnostic_time_mini_v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
proof=DIAG/'ROOT_DIAGNOSTIC_READY_REVIEW.json'
assert sha(proof)=='94c022503dce0dcd0b6d38ffefaa0d5d6e9872c5443f48e330f9d8b2c1b0abc4'
r=read(proof);assert r['passed'] and r['actual_fullfit_updates']==2000 and r['official_score'] is None
assert sha(r['zip_path'])==r['zip_sha256']=='1ba6f1f577be4930140420ca0deac0a906376f5f9f453388db014d89e741b769'
proposal=HERE.parent/'MODEL_SELECTED_NEXT_MECHANISM_PROPOSAL.json';raw=HERE/'RAW_COORDINATE_AMENDMENT.json';gate=HERE.parent/'CPU_ENGINEERING_GATE.json'
assert sha(proposal)=='ab1460c34c4e95fe2abd38810d233e93a2eea9f679fbc52e8e8c3bf35f205026'
assert sha(raw)=='04ef3a782073c6b993af44a115e5a12b69831e120811e1a422492c1728e74c45'
preserved=[OLD/'FREEZE_v3.json',OLD/'reviews/ROOT_MODEL_DREAM_BATCH_CLOSED.json',OLD/'reviews/ROOT_LIVE_SNAPSHOT_000166_REVIEW.json',proof,
 DIAG/'FULLFIT_FREEZE.json',DIAG/'READY_DIAGNOSTIC.json',DIAG/'DIAGNOSTIC_DELIVERY.json',HERE.parent.parent/'cold_sam_v1/FREEZE.json',HERE.parent.parent/'cold_sam_v1/STATE.json',
 HERE.parent.parent/'cold_sam_recovery_guard_v1/ROOT_FIXED_PAIRED_SAM_REVIEW.json',proposal,raw,gate]
before={str(p):sha(p) for p in preserved}
stamp=datetime.now(timezone.utc).isoformat();out=HERE/('metadata_evidence_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex)
out.mkdir()
for name in ('CURRENT_STATE.json','SETTINGS.json'):
 p=TASK/name;v=read(p);assert v['active_phase']=='model_dream_cycle_v1' and v['active_phase_actual_research_AdamW_updates']==102000
 (out/('BEFORE_'+name)).write_bytes(p.read_bytes())
 v['preserved_previous_next_pipeline_aliases_before_SCARF']={k:value for k,value in v.items() if k.startswith('next_pipeline_')}
 v.update(metadata_updated_at_utc=stamp,diagnostic_candidate_preparing_not_exported_or_submitted=False,
   diagnostic_status='export_ready_not_uploaded',diagnostic_submission_in_flight=False,diagnostic_official_score=None,
   diagnostic_root_ready_review=str(proof),diagnostic_root_ready_review_sha256=sha(proof),
   diagnostic_ready_receipt=str(DIAG/'READY_DIAGNOSTIC.json'),diagnostic_ready_receipt_sha256=sha(DIAG/'READY_DIAGNOSTIC.json'),
   diagnostic_submission_zip=r['zip_path'],diagnostic_submission_zip_sha256=r['zip_sha256'],
   diagnostic_fullFIT_actual_AdamW_updates=2000,diagnostic_fullFIT_actual_backward_calls=2000,
   diagnostic_updates_are_separate_from_fold_research_and_policy_reward=True,
   diagnostic_delivery=str(DIAG/'DIAGNOSTIC_DELIVERY.json'),diagnostic_delivery_sha256=sha(DIAG/'DIAGNOSTIC_DELIVERY.json'),
   new_submission_zip=True,new_official_gain=False,new_official_gain_or_submission_zip=True,
   new_official_gain_or_submission_zip_alias_scope='Diagnostic ZIP ready only; official score null, no promotion or gain',
   automatic_competition_upload=False,promotion=False,official_score_claimed=False,
   next_independent_proposal=str(proposal),next_independent_proposal_sha256=sha(proposal),
   next_phase_status='feature_contrastive_source_packet_worker_controller_engineering_no_training',
   next_phase_implementation_authority=str(HERE.parent),next_phase_GPU_research_running_claimed=False,
   next_pipeline_name='feature_contrastive_v1',next_pipeline_model_owner='gpu_next_structure_scout',
   next_pipeline_worker_owner='gpu_next_structure_scout/cold_source_static_guard',next_pipeline_controller_owner='deepseek_today_acceptance',
   next_pipeline_engineering_in_progress=True,next_pipeline_GPU_research_training_active=False,next_pipeline_GPU_training_active=False,
   next_pipeline_research_launch_claimed=False,next_pipeline_actual_research_updates=0,next_pipeline_status='source_packet_engineering_no_freeze_or_training',
   next_pipeline_raw_coordinate_amendment=str(raw),next_pipeline_raw_coordinate_amendment_sha256=sha(raw),
   next_pipeline_raw_packets=read(raw)['separated_packets'],next_pipeline_CPU_primitive_gate=str(gate),next_pipeline_CPU_primitive_gate_sha256=sha(gate),
   next_pipeline_CPU_synthetic_engineering_updates=76,next_pipeline_CUDA_engineering_passed=False,
   next_pipeline_CUDA_engineering_authority=None,next_pipeline_CUDA_engineering_sha256=None,
   next_pipeline_CUDA_engineering_remote_directory=None,next_pipeline_engineering_actual_AdamW_updates=0,
   next_pipeline_engineering_actual_backward_calls=0,next_pipeline_engineering_current_alias_scope='Current SCARF CUDA engineering0; prior Mini/NCA15 remains historical',
   next_pipeline_engineering_execution_receipt=None,next_pipeline_engineering_execution_receipt_sha256=None,
   next_pipeline_gate_worker_source_hashes=None,next_pipeline_root_freeze_pending=True,next_pipeline_root_final_source_review_in_progress=True,
   next_pipeline_planned_fixed_chain_count=12,next_pipeline_planned_worker_cap=8,next_pipeline_planned_threads_per_worker=2,
   next_pipeline_planned_minimum_updates_not_admitted=108000,next_pipeline_planned_queue_is_not_actual_training=True,
   real_source_and_recipe_freeze_sha256=sha(OLD/'FREEZE_v3.json'),
   active_phase_completed_research_updates_alias_scope='Closed model_dream fold batch only:102000; historical SAM pair2000 and diagnostic fullFIT2000 are separate',
   current_worker_count=0,current_queued_count=0,GPU_research_training_currently_active=False)
 tmp=p.with_name(p.name+'.diagnostic_ready_pending');assert not tmp.exists()
 tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');tmp.replace(p)
sup=TASK/'SUPERVISOR.txt';(out/'BEFORE_SUPERVISOR.txt').write_bytes(sup.read_bytes())
header=(f'CURRENT ROOT CLOSED + ONE DIAGNOSTIC READY ({stamp})\n'
 f'Fold scientific closure stays9chains/16segments/102000updates/43zero-update saved audits: {OLD / "reviews/ROOT_MODEL_DREAM_BATCH_CLOSED.json"}\n'
 'No completed controller restart. Current research workers/queue0; cap8/thread2 remain limits.\n'
 f'Diagnostic export_ready_not_uploaded: {r["zip_path"]}\nZIP SHA256: {r["zip_sha256"]}\n'
 f'Root independent ready proof: {proof}\nProof SHA256: {sha(proof)}\n'
 'Exactly2000 extra fullFIT diagnostic updates, not fold-research reward; Iron322exactE235, Time322new. Official score=null; no promotion, no automatic competition upload.\n'
 f'Next independent source: {proposal}\nProposal SHA256: {sha(proposal)}\n'
 f'RAW coordinate amendment: {raw}\nRAW amendment SHA256: {sha(raw)}\n'
 'SCARF source/packet/worker/controller ENGINEERING only. CPU synthetic76updates43checks passed; raw3fold assembly0updates. No new CUDA gate/freeze/remote transfer/research launch.\n'
 'Fresh raw FIT IDs match current source; SSL capsule features-only, labels/query features physically separated. Onlyidentity/marginalSSL6000; all12heads prospective primary6000 before any continuation admission.\n'
 'Official diagnostic scalar informs broad diagnosis only, never SSL/head checkpoint, parameter choice, policy reward or hidden-label inference.\n'
 '\n----- PRESERVED PRIOR SUPERVISION -----\n')
sup.write_text(header+sup.read_text(encoding='utf-8'),encoding='utf-8')
after={str(p):sha(p) for p in preserved};assert before==after
receipt=dict(schema='diagnostic_ready_and_SCARF_engineering_mutable_metadata_v1',at_utc=stamp,
 diagnostic_root_proof_sha256=sha(proof),diagnostic_zip_sha256=r['zip_sha256'],official_score=None,
 fold_research_actual_updates_unchanged=102000,diagnostic_fullFIT_updates_separate=2000,
 next_SCARF_research_updates=0,next_SCARF_CUDA_updates=0,raw_packet_assembly_updates=0,
 source_immutability_before=before,source_immutability_after=after,
 current_metadata={n:sha(TASK/n) for n in ('CURRENT_STATE.json','SETTINGS.json','SUPERVISOR.txt')})
(out/'RECEIPT.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(dict(path=str(out/'RECEIPT.json'),sha256=sha(out/'RECEIPT.json')),ensure_ascii=False))

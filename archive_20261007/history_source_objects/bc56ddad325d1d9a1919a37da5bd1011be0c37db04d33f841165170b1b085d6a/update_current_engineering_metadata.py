"""Only mutable task supervision; preserve closed studies and official receipts."""
import datetime,hashlib,json,shutil,uuid
from pathlib import Path
TASK=Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
BASE=Path(r'D:\AI+钢铁\research\gpu_next_structure_scout_20261003\followup_model_proposal_v1')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p,h=None):
    if h is not None:assert sha(p)==h
    return json.loads(Path(p).read_text('utf-8-sig'))
def put(p,v):
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    return {'path':str(p),'sha256':sha(p)}
now=datetime.datetime.now(datetime.timezone.utc).isoformat()
out=BASE/'stage_runtime_v1'/('metadata_update_'+uuid.uuid4().hex);out.mkdir()
receipt=TASK/'official_feedback/SP1_20261003_1e2f6de020fb/ROOT_BOUND_OFFICIAL_RECEIPT.json'
review=receipt.parent/'astra_ultra_review_v1/INDEPENDENT_SP1_OFFICIAL_REVIEW.json'
r=load(receipt,'23eefed7f104f670ba4530d3961aaeb0205ddb533d95601b2bb0f61fae99d60d')
load(review,'f06bbbbc0162d72ff6ddcee9b76a6d525c544972b747ed7ba6fbf27c5a5564f9')
cpu=BASE/'root_warm_admission_v1/ROOT_CPU_ENGINEERING_GATE.json'
load(cpu,'a871b527b547eb5863f00ffc53f654b9faa79a8726ce11663a333b21707aa5e7')
assembly=BASE/'stage_runtime_v1/capsule_assembly_v1/CAPSULE_ASSEMBLY.json'
a=load(assembly,'4f934f406a33331cbcfd2571bb3712dfab779e7b326d5ef4c94d2004c4726cca')
assert a['optimizer_updates']==a['model_calls']==a['query_truth_reads']==0
directive=out/'USER_LATEST_SUBMISSION_RESOURCE_DIRECTIVE.json'
dref=put(directive,{'schema':'task_human_submission_resource_directive_v1','at_utc':now,
 'source':'Latest direct human instruction relayed by root in this task; not live website counter verification',
 'date':'2026-10-03','competition_daily_quota':5,'today_remaining_human_reported':3,
 'other_Codex_remaining_human_reported':1,'today_used_inferred_from_remaining':None,
 'wait_for_improvement_evidence_before_new_submission':True,'automatic_upload_authorized':False,
 'official_feedback_is_fit_epoch_gate_or_policy_reward':False,
 'dedicated_GPU_effective_training_authorized':True,'max_frozen_workers':8,'threads_per_worker':2,
 'current_new_scientific_training_started':False})
updates={
 'metadata_updated_at_utc':now,'next_phase_status':'warm_supervised_adaptation_source_capsule_integration_pending_CUDA_and_new_admission',
 'next_pipeline_status':'source_implemented_core_CPU_passed_worker_controller_integration_pending_actual_CUDA',
 'next_pipeline_engineering_in_progress':True,'next_pipeline_source_implemented':True,'next_pipeline_source_code_implemented':True,
 'next_pipeline_controller_implemented':True,'next_pipeline_worker_implemented':True,
 'next_pipeline_CPU_engineering_passed':False,'next_pipeline_core_CPU_engineering_passed':True,
 'next_pipeline_core_CPU_engineering_authority':str(cpu),'next_pipeline_core_CPU_engineering_authority_sha256':sha(cpu),
 'next_pipeline_CUDA_engineering_passed':False,'next_phase_GPU_research_running_claimed':False,
 'next_pipeline_scientific_updates_completed':0,'next_pipeline_scientific_freeze':None,
 'next_phase_implementation_authority':str(BASE),'next_pipeline_capsule_assembly':str(assembly),
 'next_pipeline_capsule_assembly_sha256':sha(assembly),'next_pipeline_core_source_sha256':a['model_bundle_sha256'],
 'next_pipeline_worker_source_bundle_sha256':a['source_bundle_sha256'],
 'next_pipeline_core_owner':'/root/gpu_followup_mechanism',
 'next_pipeline_controller_owner':'/root/gpu_next_structure_scout/cold_source_static_guard',
 'next_pipeline_worker_capsule_owner':'/root/gpu_next_structure_scout',
 'next_pipeline_CPU_initial_states_are_GPU_proof':False,
 'latest_diagnostic_candidate_status':'submitted_user_reported_negative_not_promoted',
 'latest_diagnostic_candidate_official_score':96.5081,
 'latest_diagnostic_candidate_official_score_source':'human reported exact attached SP1 ZIP; independently artifact-bound, official website not queried',
 'latest_diagnostic_candidate_scientific_promotion':False,
 'latest_diagnostic_candidate_official_delta_vs_reported_E235':-.0055,
 'latest_diagnostic_candidate_official_receipt':str(receipt),'latest_diagnostic_candidate_official_receipt_sha256':sha(receipt),
 'latest_diagnostic_candidate_independent_official_review':str(review),'latest_diagnostic_candidate_independent_official_review_sha256':sha(review),
 'latest_diagnostic_candidate_original_READY_record_immutable':True,
 'new_official_gain':False,'active_phase_official_feedback_is_policy_reward':False,
 'competition_today_used_human_reported':None,'competition_today_remaining_human_reported':3,
 'other_Codex_today_remaining_human_reported':1,'competition_latest_counter_source':'latest human message relayed by root, not live account verification',
 'latest_user_submission_resource_directive':dref['path'],'latest_user_submission_resource_directive_sha256':dref['sha256']}
changed=[]
for name in ('CURRENT_STATE.json','SETTINGS.json'):
    p=TASK/name;old=p.read_bytes();shutil.copyfile(p,out/(name+'.before'))
    v=load(p);v.setdefault('mutable_metadata_history',[]).append({'at_utc':now,'saved_previous_bytes':str(out/(name+'.before')),'previous_sha256':hashlib.sha256(old).hexdigest(),
        'previous_latest_candidate_status':v.get('latest_diagnostic_candidate_status'),'previous_official_score':v.get('latest_diagnostic_candidate_official_score'),
        'previous_next_pipeline_status':v.get('next_pipeline_status'),'previous_today_used':v.get('competition_today_used_human_reported')})
    v.update(updates);put(p,v);changed.append({'path':str(p),'before_sha256':hashlib.sha256(old).hexdigest(),'after_sha256':sha(p)})
p=TASK/'SUPERVISOR.txt';old=p.read_bytes();shutil.copyfile(p,out/'SUPERVISOR.txt.before')
text=(f'CURRENT CLOSED SCIENCE / NEW WARM ENGINEERING ({now})\n'
 'Old feature_contrastive_v1 remains rootclosed:108000 updates,18segments,60saved audits,snapshot151;0current research workers/queue. Old FREEZE/source/STOP unchanged.\n'
 'New warm supervised stage: core ef07 implemented and Root CPU authority passed; 6 FIT-only training capsules and 6 separate query-feature audit capsules assembled. Worker/controller integration and independent CUDA/source admission pending. No new scientific freeze/launch, CPU initial bindings are NOT GPU transition proof.\n'
 f'Assembly:{assembly}\nSHA256:{sha(assembly)}\nCore CPU authority:{cpu}\nSHA256:{sha(cpu)}\n'
 'SP1 latest exact attachment1e2f official human-reported96.5081 versus E23596.5136:negative-.0055,not promoted. Historical tuned-bank cache-level diagnostic; original READY history preserved. Official feedback is not fit/epoch/lambda/gate/reward; no fixed-package rescue.\n'
 f'Bound receipt:{receipt}\nSHA256:{sha(receipt)}\nIndependent review:{review}\nSHA256:{sha(review)}\n'
 'Latest human report:Oct3 remaining3, otherCodex remaining1; live account counter not independently checked. Prior used0 is historical. Wait for improvement evidence; no automatic upload.\n'
 f'Latest directive:{dref["path"]}\nSHA256:{dref["sha256"]}\n\n----- PRESERVED PRIOR SUPERVISION -----\n')
p.write_bytes(text.encode()+old);changed.append({'path':str(p),'before_sha256':hashlib.sha256(old).hexdigest(),'after_sha256':sha(p)})
ref=put(out/'RECEIPT.json',{'schema':'mutable_warm_engineering_metadata_update_v1','at_utc':now,'changed':changed,'user_directive':dref,
 'frozen_source_or_state_modified':False,'training_or_audit_or_metric_or_SSH_calls':0,'current_GPU_training_claimed':False})
print(json.dumps(ref,ensure_ascii=False))

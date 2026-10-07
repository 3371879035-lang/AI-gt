"""Mutable component state from actual receipts, never frozen records or training."""
import datetime,hashlib,json,shutil,uuid
from pathlib import Path
BASE=Path(r'D:\AI+钢铁\research\gpu_next_structure_scout_20261003\followup_model_proposal_v1')
TASK=BASE.parent.parent/'gpu_breakthrough_20261003'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p,h):
    assert sha(p)==h;return json.loads(Path(p).read_text('utf-8-sig'))
def ref(p):return {'path':str(p),'sha256':sha(p)}
def put(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');return ref(p)
cpu=BASE/'stage_runtime_v1/CPU_cli_check_f94cf14ec5194b3485bba9e74bd78bd0/CPU_PIPELINE_GATE.json'
c=load(cpu,'f7d43938b8dff6c2fdca4a215c4dfbde05f1325ff11b616208dd69a45c413008');assert c['passed'] and c['actual_FIT_optimizer_updates']==0
gpu=BASE/'root_warm_admission_v1/ROOT_ACTUAL_CUDA_ENGINEERING_GATE.json'
g=load(gpu,'a6d3d75d2ede4f94cb769c685427d0fad5187e44757d505dce30e2262abbf761');assert g['passed'] and g['actual_engineering_updates']==42 and g['scientific_updates']==0
review=BASE/'root_warm_admission_v1/ROOT_WHOLE_SOURCE_REVIEW_v2.json'
rr=load(review,'d69a114884c0a0b4f9a32ea37ee24ed753765234458cf092c826e2b274bc180d');assert rr['passed']
assembly=BASE/'stage_runtime_v1/capsule_assembly_v2/CAPSULE_ASSEMBLY.json'
a=load(assembly,'cdd616b667f4eab8a8973c1e35a44a465d53b3aa3371b0717e1f14980f6d083e');assert a['source_bundle_sha256']==c['source_bundle_sha256']==rr['study_binding']['source_bundle_sha256']
now=datetime.datetime.now(datetime.timezone.utc).isoformat();out=BASE/'stage_runtime_v1'/('metadata_current_'+uuid.uuid4().hex);out.mkdir()
negative=put(out/'FOCUSED_PRE_CUDA_CHECKS.json',{'schema':'worker_pre_CUDA_guard_focused_checks_v1','passed':True,
 'source_bundle_sha256':a['source_bundle_sha256'],'worker_sha256':a['source_hashes']['research_worker.py'],
 'check_source':ref(BASE/'stage_runtime_v1/check_pre_cuda_guard.py'),
 'cases':[{'case':'missing','expected_actual_error':'Missing closed signed admission','CUDA_probes':0},
 {'case':'wrong-hash','expected_actual_error':'Actual admission reference bytes freeze','CUDA_probes':0}],
 'actual_fixture_calls':2,'actual_FIT_or_query_tensor_reads':0,'model_calls':0,'updates':0,'backward_calls':0,
 'first_fixture_failure_preserved':{'cause':'One mock function assigned to three different Torch APIs gave torch._dynamo duplicate-rule AssertionError before intended guard checks.',
 'cases_attempted':2,'model_or_update_calls':0,'not_a_model_negative':True,
 'repair':'Three distinct mock functions; no worker/core source change for this fixture repair.'}})
updates={'metadata_updated_at_utc':now,'next_phase_status':'warm_source_reviewed_native_entry_finalization_pending_representative_zero_GPU_check_and_live_admission',
 'next_pipeline_status':'six_source_reviewed_CPU_entry_passed_core_CUDA42_passed_native_fixture_complete_pending_GPU_entry_and_live_admission',
 'next_pipeline_source_code_implemented':True,'next_pipeline_source_implemented':True,'next_pipeline_engineering_in_progress':True,
 'next_pipeline_CPU_engineering_passed':True,'next_pipeline_CPU_engineering_authority':str(cpu),'next_pipeline_CPU_engineering_sha256':sha(cpu),
 'next_pipeline_core_CUDA_engineering_passed':True,'next_pipeline_core_CUDA_engineering_authority':str(gpu),
 'next_pipeline_core_CUDA_engineering_authority_sha256':sha(gpu),'next_pipeline_core_CUDA_actual_engineering_updates':42,
 'next_pipeline_CUDA_engineering_passed':False,'next_pipeline_CUDA_engineering_alias_scope':'Whole worker representative zero-entry GPU/query check pending; mathematical core42 gate passed separately.',
 'next_pipeline_source_review_authority':str(review),'next_pipeline_source_review_authority_sha256':sha(review),
 'next_pipeline_source_review_in_progress':False,'next_pipeline_capsule_assembly':str(assembly),'next_pipeline_capsule_assembly_sha256':sha(assembly),
 'next_pipeline_worker_source_bundle_sha256':a['source_bundle_sha256'],'next_pipeline_worker_pre_CUDA_negative_checks':negative,
 'next_pipeline_GPU_training_active':False,'next_pipeline_GPU_research_training_active':False,'next_pipeline_research_launch_claimed':False,
 'next_pipeline_actual_research_updates':0,'next_pipeline_GPU_initials_are_actual_core_GPU_evidence':True,
 'next_pipeline_native_source_status':'implemented_source_only_actual_synthetic_adapter_gates_passed_no_native_launch',
 'next_pipeline_source_freeze_status':'Root source-only freeze/views created; distinct future live admission not yet granted'}
changed=[]
for name in ('CURRENT_STATE.json','SETTINGS.json'):
    p=TASK/name;v=json.loads(p.read_text('utf-8-sig'));shutil.copyfile(p,out/(name+'.before'))
    v.setdefault('mutable_metadata_history',[]).append({'at_utc':now,'saved_previous_bytes':str(out/(name+'.before')),'previous_sha256':sha(p)})
    v.update(updates);changed.append(put(p,v))
p=TASK/'SUPERVISOR.txt';old=p.read_bytes();shutil.copyfile(p,out/'SUPERVISOR.txt.before')
new=(f'CURRENT WARM COMPONENT ENGINEERING ({now})\n'
 'Old SCARF science remains closed108000/18/60, snapshot151;0new science and no current research launch. Official SP1 reported96.5081 negative/notpromoted remains separate from reward and gates;latest human remaining3/otherCodex1.\n'
 f'Current physical worker6:{a["source_bundle_sha256"]};unchanged model2:{a["model_bundle_sha256"]}. Actual new CPU worker/fresh audit stage0 PASS;actual missing/changed gate tests reject before allCUDA probes.\n'
 f'CPU worker gate:{cpu}\nSHA256:{sha(cpu)}\nRoot mathematical CUDA42+fresh savedFIT gate:{gpu}\nSHA256:{sha(gpu)}\n'
 'Core CUDA42 is engineering only. Six actualGPU initialbindings available. Root whole-source review/source-only freeze is ready; representative zero-update wholeworker GPU/query check and single live admission pending. Native adapter source/necessary synthetic fixtures complete, no production launch yet.\n'
 f'Source review:{review}\nSHA256:{sha(review)}\nFocused preCUDA checks:{negative["path"]}\nSHA256:{negative["sha256"]}\n\n----- PRESERVED PRIOR SUPERVISION -----\n')
p.write_bytes(new.encode()+old);changed.append(ref(p))
receipt=put(out/'RECEIPT.json',{'schema':'mutable_actual_warm_components_update_v1','at_utc':now,'changed':changed,'focused_checks':negative,
 'frozen_records_modified':False,'training_audit_metric_or_SSH_calls':0,'scientific_running_claimed':False})
print(json.dumps(receipt,ensure_ascii=False))

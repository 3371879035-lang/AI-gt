"""Current source and actual engineering receipts; no scientific/native action."""
import ast,datetime,hashlib,json,shutil,uuid
from pathlib import Path
BASE=Path(r'D:\AI+钢铁\research\gpu_next_structure_scout_20261003\followup_model_proposal_v1')
TASK=BASE.parent.parent/'gpu_breakthrough_20261003'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ref(p):return {'path':str(p),'sha256':sha(p)}
def load(p,h):
    assert sha(p)==h;return json.loads(Path(p).read_text('utf8'))
def put(p,v):
    assert not p.exists();p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');return ref(p)
assembly=BASE/'stage_runtime_v1/capsule_assembly_v2/CAPSULE_ASSEMBLY.json'
a=load(assembly,'cdd616b667f4eab8a8973c1e35a44a465d53b3aa3371b0717e1f14980f6d083e')
cap=Path(next(iter(a['capsules'].values()))['path'])
for n,h in a['source_hashes'].items():assert sha(cap/n)==h;ast.parse((cap/n).read_text('utf8'))
cpu=BASE/'stage_runtime_v1/CPU_cli_check_f94cf14ec5194b3485bba9e74bd78bd0/CPU_PIPELINE_GATE.json'
load(cpu,'f7d43938b8dff6c2fdca4a215c4dfbde05f1325ff11b616208dd69a45c413008')
coregpu=BASE/'root_warm_admission_v1/ROOT_ACTUAL_CUDA_ENGINEERING_GATE.json'
load(coregpu,'a6d3d75d2ede4f94cb769c685427d0fad5187e44757d505dce30e2262abbf761')
zero=BASE/'root_warm_admission_v1/zero_worker_GPU_entry_v2/ROOT_ZERO_GPU_ENTRY_GATE.json'
z=load(zero,'ee07bec322a6cfc04ec64aabf02f9ab230d6934610eae85c970983b4e812397e');assert z['passed'] and z['worker_source_bundle_sha256']==a['source_bundle_sha256']
for phase in ('main','fresh'):
    q=z['actual'][phase];assert q['actual_completed_steps']==q['optimizer_updates']==q['backward_calls']==q['scientific_updates']==0
assert z['actual']['fresh']['same_GPU_parent_query_prediction_exact']
locked={'control_schema.py':'ae5e6b98faf1d14b345f4f4563f046ce186b29f89deb07830ceb684f6f1b9add',
 'adaptation_controller.py':'f710681663b3a0f504a2e6791367222984271a198ad63d894d12bcc239e8e31e',
 'local_scorer.py':'7c8e68f264d9c4829d6a52627b9f77aba7274f7f6f97b31fb655e45695b04c4c',
 'warm_native_transport.py':'3bcfb11c1a61883d36612f9540c47818862e776f134d5aa567e105789c191a29',
 'warm_runtime_adapter.py':'31b206933d6b6d08ec04b65b5595e80e29a8dc1248a7b262b3b05b7ed67ebc57'}
for n,h in locked.items():assert sha(BASE/'controller_v1'/n)==h
nativegate=BASE/'controller_v1/native_fixture_be4b40ea84a5430fa9084e3e1fc97214/RECEIPT.json'
load(nativegate,'8187a4cb77d1a81a2d397368afb950fe71fa5b65c89455d333d48d62b0317bc1')
freezeassembly=BASE/'root_warm_admission_v1/whole_source_freeze_v2/ASSEMBLY_RECEIPT.json'
fa=load(freezeassembly,'244aedf9a233327bb2d85b50d643e30b8610295efebc4c4cf3c8bb3865149d76')
delivery={'schema':'warm_adaptation_complete_source_engineering_delivery_v2','status':'SOURCE_CPU_CORE_CUDA_AND_REPRESENTATIVE_ZERO_GPU_ENTRY_PASSED_PENDING_ROOT_NATIVE_LIVE_ADMISSION',
 'at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'proposal_sha256':a['proposal_sha256'],
 'model_source_bundle_sha256':a['model_bundle_sha256'],'worker_source_bundle_sha256':a['source_bundle_sha256'],
 'worker_sources':{n:ref(cap/n) for n in a['source_hashes']},'controller_and_native_sources':{n:ref(BASE/'controller_v1'/n) for n in locked},
 'capsule_assembly':ref(assembly),'CPU_worker_entry_and_fresh_saved_audit':ref(cpu),'actual_core_CUDA_gate':ref(coregpu),
 'actual_representative_zero_GPU_entry_gate':ref(zero),'native_fixture':ref(nativegate),'Root_whole_source_freeze_and_views':ref(freezeassembly),
 'source_inputs':ref(BASE/'stage_runtime_v1/production_source_inputs_v2/SOURCE_REVIEW_INPUTS.json'),
 'base_staging_plan':ref(BASE/'stage_runtime_v1/production_source_inputs_v2/UPLOAD_PLAN_BASE.json'),
 'pure_assembler':ref(BASE/'stage_runtime_v1/assemble_production_contract.py'),
 'actual_engineering_optimizer_updates':42,'actual_representative_zero_entry_optimizer_updates':0,'new_scientific_updates':0,
 'Root_source_freeze_byte_sha256':fa['whole_freeze']['sha256'],'canonical_remote_root':'/home/ubuntu/ai_gt_gpu_20261003/warm_adaptation_research_v1',
 'source_math_or_old_frozen_records_modified':False,
 'engineering_coverage':'12core arms main2+fresh step1 replay1+6independentplain oracle1;48core states;whole entry/query additionally1f0MT main+fresh step0 only. Not12full scientific trajectories.',
 'lineage':'Exact six SSL6000/frozenhead6000 terminals;new warm stage6000 preserves headmoments/RNG and appends freshencoder group;lambda0/.01 fixed factor.',
 'launch_conditions':['One Root admission bound to wholefreeze/source/projection/actualgates/native2',
    'Final exact canonicalPOSIX contract and local mirror policy schema/hash validation','Own identity first and once native driver launch'],
 'remaining':'Root production config/mirror projection signature and one native launch; no automatic launch by this delivery.'}
d=put(BASE/'stage_runtime_v1/SOURCE_DELIVERY_v2.json',delivery)
out=BASE/'stage_runtime_v1'/('metadata_final_engineering_'+uuid.uuid4().hex);out.mkdir();now=delivery['at_utc'];changed=[]
updates={'metadata_updated_at_utc':now,'next_pipeline_status':'necessary_source_and_engineering_gates_passed_preparing_Root_bound_native_live_admission',
 'next_phase_status':'warm_stage_source_freeze_ready_engineering_passed_no_scientific_launch',
 'next_pipeline_CUDA_engineering_passed':True,'next_pipeline_CUDA_engineering_authority':str(zero),
 'next_pipeline_CUDA_engineering_sha256':sha(zero),'next_pipeline_CUDA_engineering_scope':'core12arms+one representative wholeworker/query stage0,not12scientific trajectories',
 'next_pipeline_core_CUDA_engineering_passed':True,'next_pipeline_source_delivery':d['path'],'next_pipeline_source_delivery_sha256':d['sha256'],
 'next_pipeline_scientific_freeze':str(freezeassembly.parent/'FREEZE.json'),'next_pipeline_scientific_freeze_sha256':fa['whole_freeze']['sha256'],
 'next_pipeline_source_freeze_status':'Root signed source-only, scientificlive admission pending',
 'next_pipeline_GPU_research_training_active':False,'next_pipeline_GPU_training_active':False,'next_pipeline_research_launch_claimed':False,
 'next_pipeline_actual_research_updates':0,'next_pipeline_current_worker_count':0,'next_pipeline_current_queued_count':0}
for name in ('CURRENT_STATE.json','SETTINGS.json'):
    p=TASK/name;shutil.copyfile(p,out/(name+'.before'));v=json.loads(p.read_text('utf-8-sig'))
    v.setdefault('mutable_metadata_history',[]).append({'at_utc':now,'saved_previous_bytes':str(out/(name+'.before')),'previous_sha256':sha(p)})
    v.update(updates);p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf8');changed.append(ref(p))
p=TASK/'SUPERVISOR.txt';old=p.read_bytes();shutil.copyfile(p,out/'SUPERVISOR.txt.before')
text=(f'LATEST WARM NECESSARY ENGINEERING CLOSED ({now})\n'
 'Source currentd45/coreef07 signedsourcefreezedb27; CPUactualentry/fresh0 and coreCUDA42+representativef0MT GPUentry/fresh0 PASS. Wholeentry confirms fullstate/FITbyteexact+oldGPUparentqueryexact andquerygroup/stateunchanged. Constructorbudget2unused;allnewscience0. No currentresearchdriver/workers/queue; Root native liveadmission/config pending.\n'
 f'Complete source delivery:{d["path"]}\nSHA256:{d["sha256"]}\nZero GPU representative gate:{zero}\nSHA256:{sha(zero)}\n'
 'OldSCARF108000/18/60 closed151 remains main scientific history, oldfrozen/sources untouched. SP1reported96.5081negative/notpromoted is notepoch/lambda/gate/reward; latest human remaining3/otherCodex1, waitforimprovement.\n\n----- PRESERVED PRIOR SUPERVISION -----\n')
p.write_bytes(text.encode()+old);changed.append(ref(p))
m=put(out/'RECEIPT.json',{'schema':'mutable_actual_warm_complete_engineering_update_v1','source_delivery':d,'changed':changed,
 'training_audit_metric_or_SSH_calls':0,'new_scientific_training_claimed':False,'frozen_records_modified':False})
print(json.dumps({'source_delivery':d,'metadata_update':m},ensure_ascii=False))

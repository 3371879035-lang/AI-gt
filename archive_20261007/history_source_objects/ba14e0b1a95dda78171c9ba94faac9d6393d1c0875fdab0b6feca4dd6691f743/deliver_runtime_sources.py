"""Actual source/capsule/API manifest; this never creates an admission or freeze."""
import ast,hashlib,json
from pathlib import Path
BASE=Path(r'D:\AI+钢铁\research\gpu_next_structure_scout_20261003\followup_model_proposal_v1')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ref(p):return {'path':str(p),'sha256':sha(p)}
a=json.loads((BASE/'stage_runtime_v1/capsule_assembly_v1/CAPSULE_ASSEMBLY.json').read_text('utf8'))
files={'feature_model.py':BASE/'proposed_source_v1/feature_model.py','adaptation_engine.py':BASE/'proposed_source_v1/adaptation_engine.py',
 'packet_contract.py':BASE.parent/'feature_contrastive_v1/production_v1/packet_contract.py',
 'research_worker.py':BASE/'stage_runtime_v1/research_worker.py','saved_audit.py':BASE/'stage_runtime_v1/saved_audit.py',
 'control_schema.py':BASE/'controller_v1/control_schema.py'}
for n,p in files.items():assert sha(p)==a['source_hashes'][n];ast.parse(p.read_text('utf8'))
other=['stage_runtime_v1/model_view_assembler.py','stage_runtime_v1/assemble_stage_capsules.py',
 'controller_v1/adaptation_controller.py','controller_v1/local_scorer.py','controller_v1/CONTROLLER_DELIVERY.json']
r={'schema':'warm_adaptation_worker_controller_source_delivery_v1','status':'source_AST_and_capsule_assembly_complete_actual_pipeline_checks_in_progress',
 'proposal':ref(BASE/'MODEL_SELECTED_FOLLOWUP_MECHANISM_PROPOSAL.json'),'model_API':ref(BASE/'MODEL_API_v2.json'),
 'core_source_bundle_sha256':a['model_bundle_sha256'],'worker_source_bundle_sha256':a['source_bundle_sha256'],
 'worker_source_files':{n:ref(p) for n,p in files.items()},'auxiliary_files':{n:ref(BASE/n) for n in other},
 'capsule_assembly':ref(BASE/'stage_runtime_v1/capsule_assembly_v1/CAPSULE_ASSEMBLY.json'),
 'worker_CLI':['<python>','-X','utf8','-B','<training capsule>/research_worker.py','--intent-json','<absolute canonical intent>',
 '--intent-sha256','<intent file SHA>','--freeze','<absolute canonical whole freeze>','--freeze-sha256','<freeze file SHA>'],
 'audit_CLI':['<python>','-X','utf8','-B','<audit capsule>/saved_audit.py','--request','<absolute saved audit request>',
 '--request-sha256','<request SHA>','--freeze','<same whole freeze>','--freeze-sha256','<same freeze SHA>'],
 'bounded_CPU_CLI':['D:\\python\\python.exe','-X','utf8','-B','<training capsule>/research_worker.py',
 '--engineering-request','<mode cpu_zero_update actual source-checked request>','--engineering-request-sha256','<SHA>'],
 'model_guard_ref_keys':['freeze','study_contract','root_admission','CPU_gate','CUDA_gate'],
 'model_guard_admission_keys':['schema','kind','arm','scope','proposal_sha256','core_source_sha256','target_updates','refs'],
 'model_views':'Pure projection of same whole nonself source freeze, six authenticated parents, exact FIT scope and prospective fixed6000 clocks; views anchor canonical training projection. Final contract byte SHA deliberately absent from views to avoid Root hash cycle.',
 'authority_DAG':['Whole6 source plus actual runtime/FIT/parent/GPU initial source review -> nonself whole FREEZE',
 'Whole FREEZE -> MODEL_FREEZE_VIEW + MODEL_STUDY_VIEW projection',
 'One Root admission binds whole source/projection and both model views and actual CPU/CUDA gates',
 'Final runtime contract and twelve intents include that same Root ref and per-chain model admission refs'],
 'source_review_must_check':['Whole source6 and mathematical source2 hashes distinct and exact',
 'Model view scope/parent checkpoint+fullstate map and same12arms/seeds/6000 projected',
 'Whole freeze has no own SHA nor future Root/engine admission dependency',
 'Actual GPU initial cache/v0/optimizer/RNG bind required; CPU bindings cannot substitute',
 'Physical training capsules have FIT only; separate audit capsules feature-query only',
 'Fresh saved decode and complete optimizer/all-RNG exact recovery; all48 newpoints audited before local truth'],
 'native_transport_implemented_here':False,'CUDA_runner_implemented_here':False,'CUDA_runner_owner':'/root/gpu_followup_mechanism',
 'remaining':['New worker CPU zero-update entry/fresh audit result','Actual Root CUDA42 engine gate +6 GPU initial bindings',
 'New canonical-POSIX/native local-mirror adapter and source-only fixtures','Root whole-pipeline source review/freeze/views/live admission'],
 'scientific_updates':0,'worker_CUDA_passed':False,'query_truth_reads':0,'SSH_calls':0,'freeze_or_live_admission_created':False}
p=BASE/'stage_runtime_v1/SOURCE_DELIVERY.json';assert not p.exists();p.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print(json.dumps(ref(p),ensure_ascii=False))
